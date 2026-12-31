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
    /// Optional per-vertex BGRA8 colors (`FColorVertexBuffer`). Empty when uncolored (byte-identical empty buffer).
    pub colors: Vec<[u8; 4]>,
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
    colors: Vec<[u8; 4]>,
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
            colors: Vec::new(),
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
        if !self.colors.is_empty() {
            self.colors.push([255, 255, 255, 255]);
        }
        idx
    }

    /// Add a vertex with an explicit per-vertex UE5 `FColor` (`[B, G, R, A]`) stored in `FColorVertexBuffer`.
    pub fn add_vertex_colored(
        &mut self,
        position: [f32; 3],
        normal: [f32; 3],
        tangent: [f32; 3],
        uv0: [f32; 2],
        bgra: [u8; 4],
    ) -> u32 {
        self.add_vertex_multi_uv_colored(position, normal, tangent, 1.0, &[uv0], bgra)
    }

    /// Add a vertex with explicit tangent-basis handedness (`binormal_sign`), multiple UV sets,
    /// and a per-vertex UE5 `FColor` (`[B, G, R, A]`) stored in `FColorVertexBuffer`.
    pub fn add_vertex_multi_uv_colored(
        &mut self,
        pos: [f32; 3],
        normal: [f32; 3],
        tangent: [f32; 3],
        binormal_sign: f32,
        uvs: &[[f32; 2]],
        color_bgra: [u8; 4],
    ) -> u32 {
        if self.colors.is_empty() && !self.positions.is_empty() {
            self.colors
                .resize(self.positions.len(), [255, 255, 255, 255]);
        }
        let idx = self.positions.len() as u32;
        self.positions.push(pos);
        self.tangents_x.push(pack_normal(tangent, 1.0));
        self.tangents_z.push(pack_normal(normal, binormal_sign));
        let mut ch = uvs.to_vec();
        ch.resize(self.num_tex_coords as usize, [0.0, 0.0]);
        self.uvs.push(ch);
        self.colors.push(color_bgra);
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
        if !self.colors.is_empty() {
            self.colors.push([255, 255, 255, 255]);
        }
        idx
    }

    pub fn add_triangle(&mut self, i0: u32, i1: u32, i2: u32) {
        self.indices.push(i0);
        self.indices.push(i1);
        self.indices.push(i2);
    }

    pub fn current_index_count(&self) -> u32 {
        self.indices.len() as u32
    }

    pub fn add_section(
        &mut self,
        material_index: i32,
        first_index: u32,
        num_triangles: u32,
        enable_collision: bool,
        cast_shadow: bool,
    ) {
        let mut flag_bits = 0;
        if enable_collision {
            flag_bits |= StaticMeshSectionFlags::ENABLE_COLLISION;
        }
        if cast_shadow {
            flag_bits |= StaticMeshSectionFlags::CAST_SHADOW
                | StaticMeshSectionFlags::VISIBLE_IN_RAY_TRACING
                | StaticMeshSectionFlags::AFFECT_DISTANCE_FIELD_LIGHTING;
        }
        self.add_section_with_flags(
            material_index,
            first_index,
            num_triangles,
            StaticMeshSectionFlags::from_bits(flag_bits),
        );
    }

    pub fn add_section_with_flags(
        &mut self,
        material_index: i32,
        first_index: u32,
        num_triangles: u32,
        flags: StaticMeshSectionFlags,
    ) {
        let start = (first_index as usize).min(self.indices.len());
        let end = start
            .saturating_add((num_triangles as usize).saturating_mul(3))
            .min(self.indices.len());
        let slice = &self.indices[start..end];
        let min_v = slice.iter().copied().min().unwrap_or(0);
        let max_v = slice.iter().copied().max().unwrap_or(0);
        self.sections.push(StaticMeshSection {
            material_index,
            first_index,
            num_triangles,
            min_vertex_index: min_v,
            max_vertex_index: max_v,
            flags,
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
            colors: self.colors,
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

/// Single axis-aligned or rotated Chaos ground-support slab (`FKBoxElem`) emitted into a hidden
/// `StaticMesh`'s `UBodySetup::AggGeom` so knocked-down `BC_PhysicsActor_C` props rest and slide
/// on road/terrain surfaces without colliding with Kunos DM vehicles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChaosSupportSlab {
    /// Center `[x, y, z]` in UE5 cm (`z = z_top - 0.5 * size_cm[2]` puts the top face at `z_top`).
    pub center_cm: [f64; 3],
    /// Rotation `[pitch, yaw, roll]` in degrees.
    pub rotation_deg: [f64; 3],
    /// Full box extents `[x, y, z]` in UE5 cm (`FKBoxElem` stores full lengths, not half-extents).
    pub size_cm: [f32; 3],
}

/// Build a hidden Chaos ground-support `StaticMeshAsset` containing `slabs` as
/// `UBodySetup::AggGeom` `FKBoxElem` primitives (`collision_profile = "BlockAll"`, zero cooked
/// Chaos trimesh needed) and a zero-section LOD0 whose vertex bounds enclose every slab.
pub fn build_chaos_support_slabs_mesh(
    package_path: impl Into<String>,
    object_name: impl Into<String>,
    slabs: &[ChaosSupportSlab],
) -> Result<StaticMeshAsset> {
    if slabs.is_empty() {
        bail!("build_chaos_support_slabs_mesh requires at least one slab");
    }
    let mut box_elems = Vec::with_capacity(slabs.len());
    let mut min_pt = [f64::INFINITY; 3];
    let mut max_pt = [f64::NEG_INFINITY; 3];

    for (idx, slab) in slabs.iter().enumerate() {
        if slab.size_cm.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            bail!(
                "ChaosSupportSlab[{idx}] requires finite positive full extents (got {:?})",
                slab.size_cm
            );
        }
        let hx = 0.5 * f64::from(slab.size_cm[0]);
        let hy = 0.5 * f64::from(slab.size_cm[1]);
        let hz = 0.5 * f64::from(slab.size_cm[2]);
        let rot = euler_deg_to_mat3(slab.rotation_deg);
        for sx in [-hx, hx] {
            for sy in [-hy, hy] {
                for sz in [-hz, hz] {
                    let world = [
                        slab.center_cm[0] + rot[0][0] * sx + rot[0][1] * sy + rot[0][2] * sz,
                        slab.center_cm[1] + rot[1][0] * sx + rot[1][1] * sy + rot[1][2] * sz,
                        slab.center_cm[2] + rot[2][0] * sx + rot[2][1] * sy + rot[2][2] * sz,
                    ];
                    for k in 0..3 {
                        min_pt[k] = min_pt[k].min(world[k]);
                        max_pt[k] = max_pt[k].max(world[k]);
                    }
                }
            }
        }
        box_elems.push(KBoxElem {
            center: slab.center_cm,
            rotation: slab.rotation_deg,
            x: slab.size_cm[0],
            y: slab.size_cm[1],
            z: slab.size_cm[2],
        });
    }

    let corners = [
        [min_pt[0] as f32, min_pt[1] as f32, min_pt[2] as f32],
        [max_pt[0] as f32, min_pt[1] as f32, min_pt[2] as f32],
        [min_pt[0] as f32, max_pt[1] as f32, min_pt[2] as f32],
        [max_pt[0] as f32, max_pt[1] as f32, min_pt[2] as f32],
        [min_pt[0] as f32, min_pt[1] as f32, max_pt[2] as f32],
        [max_pt[0] as f32, min_pt[1] as f32, max_pt[2] as f32],
        [min_pt[0] as f32, max_pt[1] as f32, max_pt[2] as f32],
        [max_pt[0] as f32, max_pt[1] as f32, max_pt[2] as f32],
    ];
    let bounds = StaticMeshBounds::from_positions(&corners);
    let lod = StaticMeshLod {
        sections: Vec::new(),
        max_deviation: 0.0,
        bounds: bounds.clone(),
        positions: corners.to_vec(),
        tangents_x: vec![pack_normal([1.0, 0.0, 0.0], 1.0); corners.len()],
        tangents_z: vec![pack_normal([0.0, 0.0, 1.0], 1.0); corners.len()],
        num_tex_coords: 1,
        use_full_precision_uvs: false,
        uvs: vec![vec![[0.0, 0.0]]; corners.len()],
        colors: Vec::new(),
        indices: Vec::new(),
        depth_only_indices: Vec::new(),
        use_32bit_indices: false,
    };
    let body_setup = BodySetupAggGeom {
        box_elems,
        sphyl_elems: Vec::new(),
        collision_profile: "BlockAll".to_string(),
        body_setup_guid: [0x22; 16],
    };
    let mut asset =
        StaticMeshAsset::new(package_path, object_name, Vec::new(), vec![lod], body_setup);
    asset.bounds = bounds;
    Ok(asset)
}

/// Convert UE5 rotator `[pitch, yaw, roll]` (degrees) to a 3x3 column-vector rotation matrix.
fn euler_deg_to_mat3(rot_deg: [f64; 3]) -> [[f64; 3]; 3] {
    let (sp, cp) = rot_deg[0].to_radians().sin_cos();
    let (sy, cy) = rot_deg[1].to_radians().sin_cos();
    let (sr, cr) = rot_deg[2].to_radians().sin_cos();
    [
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
        [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
        [sp, -cp * sr, cp * cr],
    ]
}

impl Default for BodySetupAggGeom {
    fn default() -> Self {
        Self {
            box_elems: Vec::new(),
            sphyl_elems: Vec::new(),
            collision_profile: "NoCollision".to_string(),
            body_setup_guid: [0x22; 16],
        }
    }
}

/// UE class name for an imported material in `StaticMesh::StaticMaterials`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MaterialImportClass {
    #[default]
    MaterialInstanceConstant,
    Material,
}

impl MaterialImportClass {
    pub const fn as_ue_class(self) -> &'static str {
        match self {
            Self::MaterialInstanceConstant => "MaterialInstanceConstant",
            Self::Material => "Material",
        }
    }
}

/// External material reference in `StaticMesh::StaticMaterials`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticMeshMaterialRef {
    pub package_path: String,
    pub asset_name: String,
    pub slot_name: String,
    pub class_name: MaterialImportClass,
}

/// Moderated `FStaticMeshRenderData::ScreenSize[8]` thresholds for high-poly repeated props
/// so roadside stone walls and rocks hold crisp `LOD0` well ahead of the car while still stepping
/// down earlier than [`StaticMeshAsset::new`]'s default at long range.
pub const REPEATED_HIGH_POLY_LOD_SCREEN_SIZES: [f32; 8] =
    [2.0, 0.18, 0.08, 0.035, 0.018, 0.009, 0.0045, 0.002];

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
        const DEFAULT_LOD_SCREEN_SIZES: [f32; 8] =
            [2.0, 0.10, 0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125];
        let bounds = lods.first().map(|l| l.bounds.clone()).unwrap_or_default();
        let mut lod_screen_sizes = [0.0f32; 8];
        let count = lods.len().min(8);
        if count == 0 {
            lod_screen_sizes[0] = DEFAULT_LOD_SCREEN_SIZES[0];
        } else {
            lod_screen_sizes[..count].copy_from_slice(&DEFAULT_LOD_SCREEN_SIZES[..count]);
        }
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

    /// Override `FStaticMeshRenderData::ScreenSize[8]` (up to 8 LOD thresholds; remaining slots zeroed).
    #[must_use]
    pub fn with_lod_screen_sizes(mut self, screen_sizes: &[f32]) -> Self {
        self.lod_screen_sizes = [0.0f32; 8];
        let count = screen_sizes.len().min(8);
        self.lod_screen_sizes[..count].copy_from_slice(&screen_sizes[..count]);
        self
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

        // Collect BodySetup export if present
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

        // Recover exact StaticMaterials slot order & names from the serialized tail array,
        // falling back to ImportMap scan if the tail layout does not match.
        let material_imports = parse_tail_static_materials(sm_data, &header)
            .unwrap_or_else(|| collect_material_imports(&header));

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
        // Single NumInlinedLODs: u8 immediately after the LOD array (before Nanite::FResources).
        if pos < sm_data.len() {
            pos += 1;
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
        validate_static_mesh_lods(self)?;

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

        // Deduplicate Package import when multiple slots share the same package path.
        let pkg_imp_idx = imports
            .iter()
            .enumerate()
            .find_map(|(i, imp)| {
                (imp.outer_index == 0 && imp.class_name.0 == n_pkg && imp.object_name.0 == n_mpkg)
                    .then_some(-(i as i32 + 1))
            })
            .unwrap_or_else(|| {
                let idx = -(imports.len() as i32 + 1);
                imports.push(FullImportEntry::new(n_core, n_pkg, 0, n_mpkg));
                idx
            });

        let n_mcls = match m.class_name {
            MaterialImportClass::MaterialInstanceConstant => n_mic,
            MaterialImportClass::Material => {
                push_unique_name(&mut names, m.class_name.as_ue_class())
            }
        };

        // Deduplicate material import when multiple slots share the same package, class, and asset.
        let obj_imp_idx = imports
            .iter()
            .enumerate()
            .find_map(|(i, imp)| {
                (imp.outer_index == pkg_imp_idx
                    && imp.class_name.0 == n_mcls
                    && imp.object_name.0 == n_mobj)
                    .then_some(-(i as i32 + 1))
            })
            .unwrap_or_else(|| {
                let idx = -(imports.len() as i32 + 1);
                imports.push(FullImportEntry::new(n_engine, n_mcls, pkg_imp_idx, n_mobj));
                idx
            });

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
    // UE 5.6 FStaticMeshRenderData: single NumInlinedLODs: u8 after the LOD loop (NOT per LOD).
    sm_uexp.push(asset.lods.len() as u8);

    // FStaticMeshRenderData:
    // - empty Nanite::FResources + RayTracingProxy (05 00 + 92B)
    // - empty FCardRepresentationData (05 00 + one bValid=0i32 PER LOD!)
    sm_uexp.extend_from_slice(&[0x05, 0x00]);
    sm_uexp.extend_from_slice(&[0u8; 92]);
    sm_uexp.extend_from_slice(&[0x05, 0x00]);
    for _ in 0..asset.lods.len() {
        sm_uexp.extend_from_slice(&0i32.to_le_bytes());
    }

    // FStaticMeshRenderData tail FStripDataFlags (UE 5.6: 05 01) before Bounds
    sm_uexp.extend_from_slice(&[0x05, 0x01]);
    asset.bounds.write(&mut sm_uexp);
    sm_uexp.push(1u8);
    for &sz in &asset.lod_screen_sizes {
        sm_uexp.extend_from_slice(&1i32.to_le_bytes());
        sm_uexp.extend_from_slice(&sz.to_le_bytes());
    }
    sm_uexp.extend_from_slice(&[0x05, 0x00]);
    sm_uexp.extend_from_slice(&0i32.to_le_bytes()); // bHasSpeedTreeWind = 0
    // UE 5.6 UStaticMesh::Serialize tail StaticMaterials: 40 bytes per entry
    // (MaterialInterface(4) + MaterialSlotName(8) + FMeshUVChannelInfo(24) + OverlayMaterialInterface(4)).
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
        sm_uexp.extend_from_slice(&0i32.to_le_bytes()); // OverlayMaterialInterface = None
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
    let mut unique_mat_deps = Vec::new();
    for &imp_idx in &tables.mat_import_indices {
        if !unique_mat_deps.contains(&imp_idx) {
            unique_mat_deps.push(imp_idx);
        }
    }
    preload_deps.extend_from_slice(&unique_mat_deps);
    preload_deps.push(1);
    let sm_create_before_ser = (unique_mat_deps.len() + 1) as i32;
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

fn validate_static_mesh_lods(asset: &StaticMeshAsset) -> Result<()> {
    if asset.lods.is_empty() {
        bail!(
            "Cannot serialize StaticMesh '{}' with 0 LODs",
            asset.object_name
        );
    }
    let mat_count = asset.material_imports.len();
    for (lod_idx, lod) in asset.lods.iter().enumerate() {
        if !lod.use_32bit_indices
            && let Some(&bad_idx) = lod.indices.iter().find(|&&i| i > u32::from(u16::MAX))
        {
            bail!(
                "StaticMesh '{}' LOD {lod_idx} index {bad_idx} exceeds u16::MAX with use_32bit_indices=false",
                asset.object_name
            );
        }
        if !lod.use_32bit_indices
            && let Some(&bad_idx) = lod
                .depth_only_indices
                .iter()
                .find(|&&i| i > u32::from(u16::MAX))
        {
            bail!(
                "StaticMesh '{}' LOD {lod_idx} depth-only index {bad_idx} exceeds u16::MAX with use_32bit_indices=false",
                asset.object_name
            );
        }
        let idx_len = lod.indices.len();
        let vert_len = lod.positions.len();
        for (sec_idx, sec) in lod.sections.iter().enumerate() {
            if sec.material_index < 0 || sec.material_index as usize >= mat_count {
                bail!(
                    "StaticMesh '{}' LOD {lod_idx} section {sec_idx} material_index {} out of range (material_imports={mat_count})",
                    asset.object_name,
                    sec.material_index
                );
            }
            let tri_indices = (sec.num_triangles as usize)
                .checked_mul(3)
                .with_context(|| {
                    format!(
                        "StaticMesh '{}' LOD {lod_idx} section {sec_idx} num_triangles overflows",
                        asset.object_name
                    )
                })?;
            let end_idx = (sec.first_index as usize)
                .checked_add(tri_indices)
                .with_context(|| {
                    format!(
                        "StaticMesh '{}' LOD {lod_idx} section {sec_idx} index range overflows",
                        asset.object_name
                    )
                })?;
            if end_idx > idx_len {
                bail!(
                    "StaticMesh '{}' LOD {lod_idx} section {sec_idx} index range {}..{end_idx} exceeds indices len {idx_len}",
                    asset.object_name,
                    sec.first_index
                );
            }
            if sec.num_triangles > 0 {
                if sec.min_vertex_index > sec.max_vertex_index {
                    bail!(
                        "StaticMesh '{}' LOD {lod_idx} section {sec_idx} invalid vertex range {}..={}",
                        asset.object_name,
                        sec.min_vertex_index,
                        sec.max_vertex_index
                    );
                }
                if sec.max_vertex_index as usize >= vert_len {
                    bail!(
                        "StaticMesh '{}' LOD {lod_idx} section {sec_idx} max_vertex_index {} exceeds vertex count {vert_len}",
                        asset.object_name,
                        sec.max_vertex_index
                    );
                }
            }
        }
    }
    Ok(())
}

fn is_material_class(cls: &str) -> bool {
    matches!(
        cls,
        "MaterialInstanceConstant" | "Material" | "MaterialInterface"
    )
}

fn material_ref_from_import(
    header: &UAssetHeader,
    imp_idx: i32,
    slot_name: Option<String>,
) -> Option<StaticMeshMaterialRef> {
    if imp_idx >= 0 {
        return None;
    }
    let imp = header.imports.get((-imp_idx - 1) as usize)?;
    let cls = header.name_at(imp.class_name.0)?;
    if !is_material_class(cls) {
        return None;
    }
    let asset_name = header.name_at(imp.object_name.0)?.to_string();
    let package_path = if imp.outer_index < 0 {
        header
            .imports
            .get((-imp.outer_index - 1) as usize)
            .and_then(|o| header.name_at(o.object_name.0))
            .unwrap_or("")
            .to_string()
    } else {
        String::new()
    };
    let class_name = if cls == "Material" {
        MaterialImportClass::Material
    } else {
        MaterialImportClass::MaterialInstanceConstant
    };
    let slot_name = slot_name.unwrap_or_else(|| asset_name.clone());
    Some(StaticMeshMaterialRef {
        package_path,
        asset_name,
        slot_name,
        class_name,
    })
}

fn collect_material_imports(header: &UAssetHeader) -> Vec<StaticMeshMaterialRef> {
    let mut out = Vec::new();
    for i in 0..header.imports.len() {
        let imp_idx = -(i as i32 + 1);
        if let Some(m) = material_ref_from_import(header, imp_idx, None) {
            out.push(m);
        }
    }
    out
}

/// Parse UE 5.6 `UStaticMesh::Serialize` tail `StaticMaterials` (40B per entry right at the end
/// of the `StaticMesh` export). Preserves exact slot order, duplicate material references, and slot names.
fn parse_tail_static_materials(
    sm_data: &[u8],
    header: &UAssetHeader,
) -> Option<Vec<StaticMeshMaterialRef>> {
    const ENTRY_SIZE: usize = 40;
    for cnt in 1usize..=256 {
        let total = 4 + cnt * ENTRY_SIZE;
        if sm_data.len() < total {
            break;
        }
        let start = sm_data.len() - total;
        if LittleEndian::read_i32(&sm_data[start..start + 4]) as usize != cnt {
            continue;
        }
        let mut parsed = Vec::with_capacity(cnt);
        let mut ok = true;
        for slot in 0..cnt {
            let off = start + 4 + slot * ENTRY_SIZE;
            let imp_idx = LittleEndian::read_i32(&sm_data[off..off + 4]);
            let slot_name_idx = LittleEndian::read_i32(&sm_data[off + 4..off + 8]);
            let slot_name_num = LittleEndian::read_i32(&sm_data[off + 8..off + 12]);
            let b_initialized = LittleEndian::read_i32(&sm_data[off + 12..off + 16]);
            let b_override = LittleEndian::read_i32(&sm_data[off + 16..off + 20]);
            let overlay_idx = LittleEndian::read_i32(&sm_data[off + 36..off + 40]);
            if slot_name_num != 0
                || !(0..=1).contains(&b_initialized)
                || !(0..=1).contains(&b_override)
                || overlay_idx > 0
            {
                ok = false;
                break;
            }
            let Some(slot_name) = header.name_at(slot_name_idx).map(str::to_string) else {
                ok = false;
                break;
            };
            let Some(mat_ref) = material_ref_from_import(header, imp_idx, Some(slot_name)) else {
                ok = false;
                break;
            };
            parsed.push(mat_ref);
        }
        if ok {
            return Some(parsed);
        }
    }
    None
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
                        let sf1 = sm_data[lod_cnt_pos + 5];
                        let sec_cnt =
                            LittleEndian::read_i32(&sm_data[lod_cnt_pos + 6..lod_cnt_pos + 10]);
                        if (1..=8).contains(&lod_cnt)
                            && sf0 == 0x05
                            && matches!(sf1, 0x00 | 0x08)
                            && (0..=256).contains(&sec_cnt)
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
    if *pos + 72 <= buf.len() {
        let mut bp = *pos;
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
    let mut colors = Vec::new();
    if color_num_verts > 0 {
        if *pos + 8 > buf.len() {
            bail!("Truncated FColorVertexBuffer bulk array in LOD {lod_idx}");
        }
        let c_es = LittleEndian::read_i32(&buf[*pos..*pos + 4]) as usize;
        let c_ec = LittleEndian::read_i32(&buf[*pos + 4..*pos + 8]) as usize;
        *pos += 8;
        let byte_len = c_es.saturating_mul(c_ec);
        if *pos + byte_len > buf.len() {
            bail!("Truncated FColorVertexBuffer payload in LOD {lod_idx}");
        }
        if c_es == 4 {
            colors.reserve(c_ec);
            for chunk in buf[*pos..*pos + byte_len].as_chunks::<4>().0 {
                colors.push(*chunk);
            }
        }
        *pos += byte_len;
    }

    let (indices, use_32bit_indices) = read_raw_index_buffer(buf, pos, lod_idx)?;
    let _ = read_raw_index_buffer(buf, pos, lod_idx)?;
    let (depth_only_indices, _) = read_raw_index_buffer(buf, pos, lod_idx)?;
    let _ = read_raw_index_buffer(buf, pos, lod_idx)?;
    // UE 5.6 FStaticMeshLODResources tail:
    // AreaWeightedSectionSamplers (sections.len() entries, 12B each when empty)
    // + AreaWeightedSampler (1 entry, 12B when empty) + (BuffersSize, IndexBytes, 0) (12B).
    for _ in 0..=sections.len() {
        skip_weighted_random_sampler(buf, pos, lod_idx)?;
    }
    if *pos + 12 <= buf.len() {
        *pos += 12;
    }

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
        colors,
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
    // UE 5.6 FStaticMeshLODResources: Bounds (56B) + MaxDeviation (4B) + streaming flags (12B: 0, 1, 0)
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

    // UVs TBulkDataArray: UE 5.6 uses ElementSize = single UV (4 or 8) and ElementCount = nv * ntc
    let uv_elem_size = if lod.use_full_precision_uvs {
        8i32
    } else {
        4i32
    };
    let uv_stride = uv_elem_size * ntc as i32;
    out.extend_from_slice(&uv_elem_size.to_le_bytes());
    out.extend_from_slice(&(nv * ntc as i32).to_le_bytes());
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

    let color_bytes = write_lod_color_buffer(out, lod);

    // IndexBuffer, ReversedIndexBuffer (empty), DepthOnlyIndexBuffer, ReversedDepthOnly (empty)
    // Note: WireframeIndexBuffer is omitted because FStripDataFlags (05 08) strips editor data.
    write_raw_index_buffer(out, &lod.indices, lod.use_32bit_indices);
    write_raw_index_buffer(out, &[], false);
    write_raw_index_buffer(out, &lod.depth_only_indices, lod.use_32bit_indices);
    write_raw_index_buffer(out, &[], false);

    // UE 5.6 FStaticMeshLODResources tail:
    // AreaWeightedSectionSamplers (12B * sections.len()) + AreaWeightedSampler (12B)
    // + BuffersSize (u32) + IndexBytes (u32) + 0 (u32).
    // Note: NumInlinedLODs (1B) is emitted ONCE after the LOD loop in build_static_mesh_export_body.
    let idx_elem_bytes = if lod.use_32bit_indices { 4u32 } else { 2u32 };
    let idx_bytes = (lod.indices.len() as u32) * idx_elem_bytes;
    let depth_idx_bytes = (lod.depth_only_indices.len() as u32) * idx_elem_bytes;
    let buffers_size = (lod.positions.len() as u32) * (12 + 8 + uv_stride as u32)
        + color_bytes
        + idx_bytes
        + depth_idx_bytes;
    let sampler_zero_bytes = 12 + 12 * lod.sections.len();
    out.resize(out.len() + sampler_zero_bytes, 0u8);
    out.extend_from_slice(&buffers_size.to_le_bytes());
    out.extend_from_slice(&idx_bytes.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
}

fn skip_weighted_random_sampler(buf: &[u8], pos: &mut usize, lod_idx: usize) -> Result<()> {
    if *pos + 12 > buf.len() {
        bail!("Truncated FWeightedRandomSampler in LOD {lod_idx}");
    }
    let prob_cnt = LittleEndian::read_i32(&buf[*pos..*pos + 4]);
    *pos += 4;
    if !(0..=10_000_000).contains(&prob_cnt) || *pos + (prob_cnt as usize) * 4 + 8 > buf.len() {
        bail!("Invalid FWeightedRandomSampler Prob count {prob_cnt} in LOD {lod_idx}");
    }
    *pos += (prob_cnt as usize) * 4;
    let alias_cnt = LittleEndian::read_i32(&buf[*pos..*pos + 4]);
    *pos += 4;
    if !(0..=10_000_000).contains(&alias_cnt) || *pos + (alias_cnt as usize) * 4 + 4 > buf.len() {
        bail!("Invalid FWeightedRandomSampler Alias count {alias_cnt} in LOD {lod_idx}");
    }
    *pos += (alias_cnt as usize) * 4;
    *pos += 4; // TotalWeight (f32)
    Ok(())
}

fn write_lod_color_buffer(out: &mut Vec<u8>, lod: &StaticMeshLod) -> u32 {
    let has_colors = !lod.colors.is_empty() && lod.colors.len() == lod.positions.len();
    out.extend_from_slice(&[0x05, 0x00]);
    if has_colors {
        let nv = lod.positions.len() as i32;
        out.extend_from_slice(&4i32.to_le_bytes()); // Stride = 4
        out.extend_from_slice(&nv.to_le_bytes()); // NumVertices = nv
        out.extend_from_slice(&4i32.to_le_bytes()); // TBulkDataArray ElementSize = 4
        out.extend_from_slice(&nv.to_le_bytes()); // TBulkDataArray ElementCount = nv
        for c in &lod.colors {
            out.extend_from_slice(c);
        }
        (lod.positions.len() as u32) * 4
    } else {
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        0u32
    }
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
    // Minimal unversioned UStaticMesh properties (derived-first bin/acr_stage.usmap):
    // Slot 3: StaticMaterials, Slot 26: ExtendedBounds
    let mut slots = Vec::new();
    if !mat_import_indices.is_empty() {
        slots.push((3usize, false));
    }
    slots.push((26usize, false));
    let hdr = UnversionedHeader::from_slots(&slots);
    hdr.write(out);

    if !mat_import_indices.is_empty() {
        out.extend_from_slice(&(mat_import_indices.len() as i32).to_le_bytes());
        for (&imp_idx, &slot_idx) in mat_import_indices.iter().zip(mat_slot_name_indices.iter()) {
            // FStaticMaterial unversioned: MaterialInterface(0), MaterialSlotName(1), ImportedMaterialSlotName(2)
            let sh = UnversionedHeader::from_slots(&[(0, false), (1, false), (2, false)]);
            sh.write(out);
            out.extend_from_slice(&imp_idx.to_le_bytes());
            out.extend_from_slice(&slot_idx.to_le_bytes());
            out.extend_from_slice(&0i32.to_le_bytes());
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
                class_name: MaterialImportClass::MaterialInstanceConstant,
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

    #[test]
    fn emitted_static_mesh_properties_parse_against_acr07_usmap() {
        let usmap_path = workspace_root().join("bin/acr_stage.usmap");
        if !usmap_path.is_file() {
            return;
        }
        let usmap = crate::usmap::Usmap::open(&usmap_path).unwrap();
        let mut lb = StaticMeshLodBuilder::new(2);
        let v0 = lb.add_vertex(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0],
        );
        let v1 = lb.add_vertex(
            [100.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0],
        );
        let v2 = lb.add_vertex(
            [0.0, 100.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0],
        );
        lb.add_triangle(v0, v1, v2);
        lb.add_section(0, 0, 1, true, true);
        let sm = StaticMeshAsset::new(
            "/Game/Test/SM_UsmapCheck",
            "SM_UsmapCheck",
            vec![StaticMeshMaterialRef {
                package_path: "/Game/Test/MI_Test".to_string(),
                asset_name: "MI_Test".to_string(),
                slot_name: "MI_Test".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            }],
            vec![lb.build()],
            BodySetupAggGeom::default(),
        );
        let (uasset, uexp) = sm.to_bytes().unwrap();
        let hdr = UAssetHeader::parse(&uasset).unwrap();
        let sm_exp = &hdr.exports[1];
        let sm_start = (sm_exp.serial_offset - uasset.len() as i64) as usize;
        let sm_end = sm_start + sm_exp.serial_size as usize;
        let mut pos = 0usize;
        let props = crate::properties::read_unversioned_properties(
            &uexp[sm_start..sm_end],
            &mut pos,
            &usmap,
            "StaticMesh",
        )
        .unwrap();
        assert!(props.contains_key("StaticMaterials"));
        assert!(props.contains_key("ExtendedBounds"));
    }

    #[test]
    fn oracle_terrain_static_mesh_lod_bytes_match_working_ue56_asset() {
        let path = workspace_root().join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Environments/WrcgDePanzerplatte/Meshes/SM_WrcgDePanzerplatteTerrain_0_0.uasset",
        );
        if !path.is_file() {
            return;
        }
        let orig_uexp = fs::read(path.with_extension("uexp")).unwrap();
        let sm = StaticMeshAsset::read_from_files(&path).unwrap();
        let (_new_uasset, new_uexp) = sm.to_bytes().unwrap();

        let lod_marker = [0x01u8, 0x00, 0x00, 0x00, 0x05, 0x08, 0x01, 0x00, 0x00, 0x00];
        let orig_lod_start = orig_uexp
            .windows(lod_marker.len())
            .position(|w| w == lod_marker)
            .expect("missing LOD[0] marker in orig StaticMesh")
            + 4;
        let orig_lod_end = 0x1328usize;
        let orig_lod = &orig_uexp[orig_lod_start..orig_lod_end];

        let new_lod_start = new_uexp
            .windows(lod_marker.len())
            .position(|w| w == lod_marker)
            .expect("missing LOD[0] marker in re-serialized StaticMesh")
            + 4;
        let new_lod = &new_uexp[new_lod_start..new_lod_start + orig_lod.len()];

        if new_lod != orig_lod {
            let diff_pos = new_lod
                .iter()
                .zip(orig_lod.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(orig_lod.len());
            let end = (diff_pos + 32).min(orig_lod.len());
            panic!(
                "LOD[0] diverged at relative offset 0x{diff_pos:X} (orig file 0x{:X}):\n  orig: {:02X?}\n  new:  {:02X?}",
                orig_lod_start + diff_pos,
                &orig_lod[diff_pos..end],
                &new_lod[diff_pos..end],
            );
        }
    }

    fn build_4_section_3_material_test_mesh() -> StaticMeshAsset {
        let mut lb = StaticMeshLodBuilder::new(1);
        for tri_idx in 0..4u32 {
            let x0 = tri_idx as f32 * 100.0;
            let v0 = lb.add_vertex([x0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0]);
            let v1 = lb.add_vertex(
                [x0 + 80.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0],
            );
            let v2 = lb.add_vertex(
                [x0, 80.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0],
            );
            lb.add_triangle(v0, v1, v2);
            lb.add_section(tri_idx as i32, tri_idx * 3, 1, true, tri_idx < 3);
        }
        let mats = vec![
            StaticMeshMaterialRef {
                package_path: "/Game/Test/Materials/MI_MatA".to_string(),
                asset_name: "MI_MatA".to_string(),
                slot_name: "SlotA".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            StaticMeshMaterialRef {
                package_path: "/Game/Test/Materials/MI_MatB".to_string(),
                asset_name: "MI_MatB".to_string(),
                slot_name: "SlotB".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            StaticMeshMaterialRef {
                package_path: "/Game/Test/Materials/MI_MatC".to_string(),
                asset_name: "MI_MatC".to_string(),
                slot_name: "SlotC".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            StaticMeshMaterialRef {
                package_path: "/Game/Test/Materials/MI_MatA".to_string(),
                asset_name: "MI_MatA".to_string(),
                slot_name: "SlotA_Reuse".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
        ];
        StaticMeshAsset::new(
            "/Game/Test/Props/SM_MultiMatProp",
            "SM_MultiMatProp",
            mats,
            vec![lb.build()],
            BodySetupAggGeom::default(),
        )
    }

    #[test]
    fn multi_material_static_mesh_3_slots_roundtrip_and_binary_oracle() {
        let sm = build_4_section_3_material_test_mesh();
        let (uasset, uexp) = sm.to_bytes().unwrap();
        let hdr = UAssetHeader::parse(&uasset).unwrap();

        // 5 base imports + 3 unique material (Package + MIC) pairs = 11 total imports (SlotA_Reuse deduplicated!)
        assert_eq!(hdr.imports.len(), 11);
        // StaticMesh CreateBeforeSerialization = 3 unique mat imports + BodySetup(1) = 4
        assert_eq!(hdr.exports[1].create_before_ser_deps, 4);

        // Verify tail StaticMaterials array is exactly 4 + 4 * 40 = 164 bytes right before PACKAGE_TAG
        let tail_start = uexp.len() - 4 - (4 + 4 * 40);
        assert_eq!(LittleEndian::read_i32(&uexp[tail_start..tail_start + 4]), 4);
        for slot in 0..4usize {
            let entry_off = tail_start + 4 + slot * 40;
            assert!(LittleEndian::read_i32(&uexp[entry_off..entry_off + 4]) < 0);
            assert_eq!(
                LittleEndian::read_i32(&uexp[entry_off + 12..entry_off + 16]),
                1
            );
            assert_eq!(
                LittleEndian::read_i32(&uexp[entry_off + 36..entry_off + 40]),
                0
            );
        }

        // Verify unversioned StaticMaterials parses against bin/acr_stage.usmap
        let usmap_path = workspace_root().join("bin/acr_stage.usmap");
        if usmap_path.is_file() {
            let usmap = crate::usmap::Usmap::open(&usmap_path).unwrap();
            let sm_exp = &hdr.exports[1];
            let sm_start = (sm_exp.serial_offset - uasset.len() as i64) as usize;
            let sm_end = sm_start + sm_exp.serial_size as usize;
            let mut pos = 0usize;
            let props = crate::properties::read_unversioned_properties(
                &uexp[sm_start..sm_end],
                &mut pos,
                &usmap,
                "StaticMesh",
            )
            .unwrap();
            match props.get("StaticMaterials") {
                Some(crate::properties::PropertyValue::Array(items)) => assert_eq!(items.len(), 4),
                other => panic!("expected 4 StaticMaterials, got {other:?}"),
            }
        }

        let decoded = StaticMeshAsset::from_bytes(&uasset, &uexp).unwrap();
        assert_eq!(decoded.material_imports.len(), 4);
        let slot_names: Vec<&str> = decoded
            .material_imports
            .iter()
            .map(|m| m.slot_name.as_str())
            .collect();
        assert_eq!(slot_names, vec!["SlotA", "SlotB", "SlotC", "SlotA_Reuse"]);
        assert_eq!(decoded.material_imports[3].asset_name, "MI_MatA");
        assert_eq!(decoded.lods[0].sections.len(), 4);
        assert_eq!(decoded.lods[0].sections[2].material_index, 2);
        assert_eq!(decoded.lods[0].sections[3].material_index, 3);
        assert!(decoded.lods[0].sections[0].flags.cast_shadow());
        assert!(decoded.lods[0].sections[0].flags.visible_in_ray_tracing());
        assert!(
            decoded.lods[0].sections[0]
                .flags
                .affect_distance_field_lighting()
        );
        assert!(!decoded.lods[0].sections[3].flags.cast_shadow());
        assert!(!decoded.lods[0].sections[3].flags.visible_in_ray_tracing());
        assert!(
            !decoded.lods[0].sections[3]
                .flags
                .affect_distance_field_lighting()
        );

        let tmp = std::env::temp_dir().join("ue_asset_sm_multimat_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Test/Props/SM_MultiMatProp.uasset");
        sm.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn colored_vertices_and_multi_lod_builder_and_official_road_oracle() {
        // 1. Synthetic colored 2-LOD StaticMeshAsset round-trip
        let mut lod0 = StaticMeshLodBuilder::new(1);
        let c0 = [10u8, 20, 200, 255]; // BGRA: high R (ideal line)
        let c1 = [240u8, 40, 30, 255]; // BGRA: high B (puddle)
        let c2 = [128u8, 128, 128, 128];
        let v0 = lod0.add_vertex_colored(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0],
            c0,
        );
        let v1 = lod0.add_vertex_colored(
            [100.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0],
            c1,
        );
        let v2 = lod0.add_vertex_colored(
            [0.0, 100.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0],
            c2,
        );
        lod0.add_triangle(v0, v1, v2);
        lod0.add_section(0, 0, 1, true, true);

        let mut lod1 = StaticMeshLodBuilder::new(1);
        let w0 = lod1.add_vertex_colored(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0],
            c0,
        );
        let w1 = lod1.add_vertex_colored(
            [100.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0],
            c1,
        );
        let w2 = lod1.add_vertex_colored(
            [0.0, 100.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0],
            c2,
        );
        lod1.add_triangle(w0, w1, w2);
        lod1.add_section(0, 0, 1, false, true);

        let sm = StaticMeshAsset::new(
            "/Game/Test/Roads/SM_ColoredMultiLod",
            "SM_ColoredMultiLod",
            vec![StaticMeshMaterialRef {
                package_path: "/Game/Test/Materials/MI_Road".to_string(),
                asset_name: "MI_Road".to_string(),
                slot_name: "Road".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            }],
            vec![lod0.build(), lod1.build()],
            BodySetupAggGeom::default(),
        );
        assert!((sm.lod_screen_sizes[0] - 2.0).abs() < 1e-5);
        assert!((sm.lod_screen_sizes[1] - 0.10).abs() < 1e-5);
        let four_lod = StaticMeshAsset::new(
            "/Game/Test/Roads/SM_FourLod",
            "SM_FourLod",
            Vec::new(),
            vec![
                StaticMeshLodBuilder::new(1).build(),
                StaticMeshLodBuilder::new(1).build(),
                StaticMeshLodBuilder::new(1).build(),
                StaticMeshLodBuilder::new(1).build(),
            ],
            BodySetupAggGeom::default(),
        );
        assert_eq!(
            four_lod.lod_screen_sizes,
            [2.0, 0.10, 0.04, 0.02, 0.0, 0.0, 0.0, 0.0]
        );

        let (uasset, uexp) = sm.to_bytes().unwrap();
        let rt = StaticMeshAsset::from_bytes(&uasset, &uexp).unwrap();
        assert_eq!(rt.lods.len(), 2);
        assert_eq!(rt.lods[0].colors, vec![c0, c1, c2]);
        assert_eq!(rt.lods[1].colors, vec![c0, c1, c2]);

        let tmp = std::env::temp_dir().join("ue_asset_sm_colored_lod_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Test/Roads/SM_ColoredMultiLod.uasset");
        sm.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn with_lod_screen_sizes_overrides_and_roundtrips() {
        let mut lod0 = StaticMeshLodBuilder::new(1);
        let v0 = lod0.add_vertex(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0],
        );
        let v1 = lod0.add_vertex(
            [10.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0],
        );
        let v2 = lod0.add_vertex(
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0],
        );
        lod0.add_triangle(v0, v1, v2);
        lod0.add_section(0, 0, 1, false, true);
        let sm = StaticMeshAsset::new(
            "/Game/Test/Props/SM_CustomLod",
            "SM_CustomLod",
            vec![StaticMeshMaterialRef {
                package_path: "/Game/Test/Materials/MI_Prop".to_string(),
                asset_name: "MI_Prop".to_string(),
                slot_name: "Prop".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            }],
            vec![lod0.clone().build(), lod0.build()],
            BodySetupAggGeom::default(),
        )
        .with_lod_screen_sizes(&[2.0, 0.14, 0.06]);
        let (cu, ce) = sm.to_bytes().unwrap();
        let crt = StaticMeshAsset::from_bytes(&cu, &ce).unwrap();
        assert_eq!(
            crt.lod_screen_sizes,
            [2.0, 0.14, 0.06, 0.0, 0.0, 0.0, 0.0, 0.0]
        );

        let repeated = sm.with_lod_screen_sizes(&REPEATED_HIGH_POLY_LOD_SCREEN_SIZES);
        let (ru, re) = repeated.to_bytes().unwrap();
        let rrt = StaticMeshAsset::from_bytes(&ru, &re).unwrap();
        assert_eq!(rrt.lod_screen_sizes, REPEATED_HIGH_POLY_LOD_SCREEN_SIZES);
    }

    #[test]
    fn oracle_official_road_mesh_three_lods_three_sections_and_vertex_colors() {
        // Real official ACR 0.7 3-LOD colored 3-section road mesh oracle (`SM_AlsaceS2MunsterTrack0709_Road_0`)
        let road_oracle = workspace_root().join(
            "work/acr/acr07-donors/acr/Content/Environments/AlsaceS2Munster/GeneratedSplits/SM_AlsaceS2MunsterTrack0709_Road_0.uasset",
        );
        if !road_oracle.is_file() {
            return;
        }
        let parsed = StaticMeshAsset::read_from_files(&road_oracle).unwrap();
        assert_eq!(parsed.lods.len(), 3);
        for (li, lod) in parsed.lods.iter().enumerate() {
            assert_eq!(
                lod.sections.len(),
                3,
                "official road LOD {li} must parse all 3 sections cleanly"
            );
            assert_eq!(
                lod.colors.len(),
                lod.positions.len(),
                "official road LOD {li} must decode full FColorVertexBuffer"
            );
        }
        let (rt_uasset, rt_uexp) = parsed.to_bytes().unwrap();
        let reparsed = StaticMeshAsset::from_bytes(&rt_uasset, &rt_uexp).unwrap();
        assert_eq!(reparsed.lods.len(), 3);
        for li in 0..3 {
            assert_eq!(reparsed.lods[li].sections.len(), 3);
            assert_eq!(
                reparsed.lods[li].positions.len(),
                parsed.lods[li].positions.len()
            );
        }
        assert_eq!(reparsed.lods[0].colors, parsed.lods[0].colors);
        assert_eq!(reparsed.lods[2].colors, parsed.lods[2].colors);
    }

    #[test]
    fn multi_section_multi_lod_sampler_layout_and_single_num_inlined_lods_oracle() {
        let make_lod = |tri_scale: f32| {
            let mut b = StaticMeshLodBuilder::new(1);
            for sec in 0..4i32 {
                let x0 = sec as f32 * 100.0 * tri_scale;
                let v0 = b.add_vertex([x0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0]);
                let v1 = b.add_vertex(
                    [x0 + 50.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0],
                );
                let v2 = b.add_vertex(
                    [x0, 50.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0],
                );
                let first_idx = (sec as u32) * 3;
                b.add_triangle(v0, v1, v2);
                b.add_section(sec, first_idx, 1, true, true);
            }
            b.build()
        };

        let mats: Vec<StaticMeshMaterialRef> = (0..4)
            .map(|i| StaticMeshMaterialRef {
                package_path: format!("/Game/Test/Materials/MI_Sec{i}"),
                asset_name: format!("MI_Sec{i}"),
                slot_name: format!("Slot_{i}"),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            })
            .collect();
        let sm = StaticMeshAsset::new(
            "/Game/Test/Props/SM_MultiSecMultiLod",
            "SM_MultiSecMultiLod",
            mats,
            vec![make_lod(1.0), make_lod(2.0), make_lod(3.0)],
            BodySetupAggGeom::default(),
        );

        let (uasset, uexp) = sm.to_bytes().unwrap();

        // Verify exact UE 5.6 binary invariants:
        // 1. Single NumInlinedLODs == 3 immediately before Nanite::FResources (05 00 + 92B)
        //    + FCardRepresentationData (05 00 + 3× bValid=0i32 = 12B) + stripped DistanceField (05 01)
        let mut nanite_marker = vec![0x05, 0x00];
        nanite_marker.extend_from_slice(&[0u8; 92]);
        nanite_marker.extend_from_slice(&[0x05, 0x00]);
        nanite_marker.extend_from_slice(&[0u8; 12]); // 3 LODs × bValid=0i32
        nanite_marker.extend_from_slice(&[0x05, 0x01]);
        let nanite_pos = uexp
            .windows(nanite_marker.len())
            .position(|w| w == nanite_marker.as_slice())
            .expect(
                "Nanite + per-LOD CardRepresentationData + stripped DistanceField marker missing",
            );
        assert_eq!(
            uexp[nanite_pos - 1],
            3u8,
            "NumInlinedLODs must be emitted ONCE as 3u8 right before Nanite::FResources"
        );
        // 2. 60 zero sampler bytes (`12 + 12 * 4`) right before LOD 2's 12B (BuffersSize, IndexBytes, 0)
        let lod2_sizes_pos = nanite_pos - 1 - 12;
        assert_eq!(
            &uexp[lod2_sizes_pos - 60..lod2_sizes_pos],
            &[0u8; 60],
            "4-section LOD must write 12 + 12*4 = 60 zero sampler bytes"
        );

        // 3. Full binary round-trip preserves all 3 LODs and all 4 sections per LOD
        let rt = StaticMeshAsset::from_bytes(&uasset, &uexp).unwrap();
        assert_eq!(rt.lods.len(), 3);
        for (li, lod) in rt.lods.iter().enumerate() {
            assert_eq!(lod.sections.len(), 4, "LOD {li} section count mismatch");
            assert_eq!(lod.positions.len(), 12, "LOD {li} vertex count mismatch");
            for (si, sec) in lod.sections.iter().enumerate() {
                assert_eq!(sec.material_index, si as i32);
                assert_eq!(sec.first_index, (si as u32) * 3);
                assert_eq!(sec.num_triangles, 1);
            }
        }
    }

    #[test]
    fn oracle_parse_and_roundtrip_legacy_2section_terrain_mesh() {
        let path = workspace_root().join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Environments/WrcgDePanzerplatte/Meshes/SM_WrcgDePanzerplatteTerrain_4_8.uasset",
        );
        if !path.is_file() {
            return;
        }
        let orig_uexp = fs::read(path.with_extension("uexp")).unwrap();
        let sm = StaticMeshAsset::read_from_files(&path).unwrap();

        assert_eq!(sm.material_imports.len(), 2);
        assert_eq!(sm.material_imports[0].asset_name, "MI_Terrain_4y8");
        assert_eq!(sm.material_imports[0].slot_name, "MI_Terrain_4y8");
        assert_eq!(sm.material_imports[1].asset_name, "MI_WrcgRoadSimple");
        assert_eq!(sm.material_imports[1].slot_name, "MI_WrcgRoadSimple");

        assert_eq!(sm.lods.len(), 1);
        let lod = &sm.lods[0];
        assert_eq!(lod.sections.len(), 2);
        assert_eq!(lod.positions.len(), 23_161);
        assert_eq!(lod.indices.len(), 80_835);
        assert_eq!(lod.num_tex_coords, 2);
        assert!(lod.use_full_precision_uvs);
        assert!(!lod.use_32bit_indices);
        assert_eq!(lod.colors, [] as [[u8; 4]; 0]);

        let expected_flags = StaticMeshSectionFlags::from_bits(
            StaticMeshSectionFlags::ENABLE_COLLISION
                | StaticMeshSectionFlags::CAST_SHADOW
                | StaticMeshSectionFlags::VISIBLE_IN_RAY_TRACING
                | StaticMeshSectionFlags::AFFECT_DISTANCE_FIELD_LIGHTING,
        );
        assert_eq!(
            lod.sections[0],
            StaticMeshSection {
                material_index: 0,
                first_index: 0,
                num_triangles: 25_086,
                min_vertex_index: 0,
                max_vertex_index: 23_160,
                flags: expected_flags,
            }
        );
        assert_eq!(
            lod.sections[1],
            StaticMeshSection {
                material_index: 1,
                first_index: 75_258,
                num_triangles: 1_859,
                min_vertex_index: 11_767,
                max_vertex_index: 19_122,
                flags: expected_flags,
            }
        );

        let (new_uasset, new_uexp) = sm.to_bytes().unwrap();

        // Exact byte-for-byte check of LOD[0] (2 sections, 2 full-precision UVs, 3 empty samplers, sizes)
        let lod_marker = [0x01u8, 0x00, 0x00, 0x00, 0x05, 0x08, 0x02, 0x00, 0x00, 0x00];
        let orig_lod_start = orig_uexp
            .windows(lod_marker.len())
            .position(|w| w == lod_marker)
            .expect("missing 2-section LOD[0] marker in legacy mesh")
            + 4;
        let new_lod_start = new_uexp
            .windows(lod_marker.len())
            .position(|w| w == lod_marker)
            .expect("missing 2-section LOD[0] marker in re-serialized mesh")
            + 4;
        let nanite_marker = [0x01u8, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let orig_lod_end = orig_lod_start
            + orig_uexp[orig_lod_start..]
                .windows(nanite_marker.len())
                .position(|w| w == nanite_marker)
                .expect("missing NumInlinedLODs + Nanite marker in legacy mesh");
        let orig_lod = &orig_uexp[orig_lod_start..orig_lod_end];
        let new_lod = &new_uexp[new_lod_start..new_lod_start + orig_lod.len()];
        assert_eq!(
            new_lod, orig_lod,
            "2-section legacy terrain LOD[0] must serialize byte-identically"
        );

        let rt = StaticMeshAsset::from_bytes(&new_uasset, &new_uexp).unwrap();
        assert_eq!(rt.material_imports, sm.material_imports);
        assert_eq!(rt.lods[0].sections, sm.lods[0].sections);
        assert_eq!(rt.lods[0].num_tex_coords, 2);
        assert!(rt.lods[0].use_full_precision_uvs);
        assert_eq!(rt.lods[0].indices, sm.lods[0].indices);
    }

    fn build_two_section_terrain_test_mesh() -> (
        StaticMeshAsset,
        Vec<StaticMeshMaterialRef>,
        StaticMeshSectionFlags,
    ) {
        let mut lb = StaticMeshLodBuilder::new(2).with_full_precision_uvs(true);
        let terrain_verts = [
            ([0.0, 0.0, 0.0], [0.0, 0.0], [0.0, 0.0]),
            ([12800.0, 0.0, 0.0], [1.0, 0.0], [4.0, 0.0]),
            ([12800.0, 12800.0, 0.0], [1.0, 1.0], [4.0, 4.0]),
            ([0.0, 12800.0, 0.0], [0.0, 1.0], [0.0, 4.0]),
        ];
        let t: Vec<u32> = terrain_verts
            .into_iter()
            .map(|(p, uv0, uv1)| {
                lb.add_vertex_multi_uv(p, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 1.0, vec![uv0, uv1])
            })
            .collect();
        let sec0_first = lb.current_index_count();
        lb.add_triangle(t[0], t[1], t[2]);
        lb.add_triangle(t[0], t[2], t[3]);
        lb.add_section(0, sec0_first, 2, true, true);

        let road_verts = [
            ([3200.0, 0.0, 1.5], [0.25, 0.0], [0.0, 0.0]),
            ([4000.0, 0.0, 1.5], [0.3125, 0.0], [1.0, 0.0]),
            ([4000.0, 12800.0, 1.5], [0.3125, 1.0], [1.0, 16.0]),
            ([3200.0, 12800.0, 1.5], [0.25, 1.0], [0.0, 16.0]),
        ];
        let r: Vec<u32> = road_verts
            .into_iter()
            .map(|(p, uv0, uv1)| {
                lb.add_vertex_multi_uv(p, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 1.0, vec![uv0, uv1])
            })
            .collect();
        let sec1_first = lb.current_index_count();
        lb.add_triangle(r[0], r[1], r[2]);
        lb.add_triangle(r[0], r[2], r[3]);
        let sec1_flags = StaticMeshSectionFlags::from_bits(
            StaticMeshSectionFlags::CAST_SHADOW
                | StaticMeshSectionFlags::VISIBLE_IN_RAY_TRACING
                | StaticMeshSectionFlags::AFFECT_DISTANCE_FIELD_LIGHTING,
        );
        lb.add_section_with_flags(1, sec1_first, 2, sec1_flags);

        let mats = vec![
            StaticMeshMaterialRef {
                package_path: "/Game/Test/Materials/MI_Terrain_0y0".to_string(),
                asset_name: "MI_Terrain_0y0".to_string(),
                slot_name: "TerrainSlot".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            StaticMeshMaterialRef {
                package_path: "/Game/Test/Materials/MI_WrcgRoadSimple".to_string(),
                asset_name: "MI_WrcgRoadSimple".to_string(),
                slot_name: "RoadSlot".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
        ];
        let sm = StaticMeshAsset::new(
            "/Game/Test/Meshes/SM_TwoSectionTile",
            "SM_TwoSectionTile",
            mats.clone(),
            vec![lb.build()],
            BodySetupAggGeom::default(),
        );
        (sm, mats, sec1_flags)
    }

    #[test]
    fn two_section_terrain_mesh_preserves_ranges_slots_and_validates_bounds() {
        let (sm, mats, sec1_flags) = build_two_section_terrain_test_mesh();
        let (uasset, uexp) = sm.to_bytes().unwrap();
        let hdr = UAssetHeader::parse(&uasset).unwrap();
        assert_eq!(hdr.exports[1].create_before_ser_deps, 3);

        // Tail StaticMaterials: count(4B) + 2 × 40B
        let tail = uexp.len() - 4 - (4 + 2 * 40);
        assert_eq!(LittleEndian::read_i32(&uexp[tail..tail + 4]), 2);
        let slot0_name_idx = LittleEndian::read_i32(&uexp[tail + 8..tail + 12]);
        let slot1_name_idx = LittleEndian::read_i32(&uexp[tail + 48..tail + 52]);
        assert_eq!(hdr.name_at(slot0_name_idx), Some("TerrainSlot"));
        assert_eq!(hdr.name_at(slot1_name_idx), Some("RoadSlot"));

        let rt = StaticMeshAsset::from_bytes(&uasset, &uexp).unwrap();
        assert_eq!(rt.material_imports, mats);
        assert_eq!(rt.lods[0].sections.len(), 2);
        assert_eq!(rt.lods[0].sections[0].material_index, 0);
        assert_eq!(rt.lods[0].sections[0].first_index, 0);
        assert_eq!(rt.lods[0].sections[0].num_triangles, 2);
        assert_eq!(rt.lods[0].sections[0].min_vertex_index, 0);
        assert_eq!(rt.lods[0].sections[0].max_vertex_index, 3);
        assert!(rt.lods[0].sections[0].flags.enable_collision());
        assert_eq!(rt.lods[0].sections[1].material_index, 1);
        assert_eq!(rt.lods[0].sections[1].first_index, 6);
        assert_eq!(rt.lods[0].sections[1].num_triangles, 2);
        assert_eq!(rt.lods[0].sections[1].min_vertex_index, 4);
        assert_eq!(rt.lods[0].sections[1].max_vertex_index, 7);
        assert_eq!(rt.lods[0].sections[1].flags, sec1_flags);
        assert!(!rt.lods[0].sections[1].flags.enable_collision());
        assert_eq!(rt.lods[0].uvs[6], vec![[0.3125, 1.0], [1.0, 16.0]]);

        let tmp = std::env::temp_dir().join("ue_asset_sm_2sec_terrain_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Test/Meshes/SM_TwoSectionTile.uasset");
        sm.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);

        let mut bad_mat = sm.clone();
        bad_mat.lods[0].sections[1].material_index = 2;
        assert!(bad_mat.to_bytes().is_err());

        let mut bad_range = sm.clone();
        bad_range.lods[0].sections[1].num_triangles = 3;
        assert!(bad_range.to_bytes().is_err());

        let mut bad_u16 = sm;
        bad_u16.lods[0].indices[0] = u32::from(u16::MAX) + 1;
        bad_u16.lods[0].use_32bit_indices = false;
        assert!(bad_u16.to_bytes().is_err());
    }

    #[test]
    fn chaos_support_slabs_mesh_roundtrips_box_elems_and_bounds() {
        let slabs = vec![
            ChaosSupportSlab {
                center_cm: [0.0, 0.0, -25.0],
                rotation_deg: [0.0, 0.0, 0.0],
                size_cm: [1_000.0, 800.0, 50.0],
            },
            ChaosSupportSlab {
                center_cm: [1_200.0, 400.0, -10.0],
                rotation_deg: [0.0, 90.0, 0.0],
                size_cm: [600.0, 200.0, 40.0],
            },
        ];
        assert!(
            build_chaos_support_slabs_mesh("/Game/Test/SM_Bad", "SM_Bad", &[]).is_err(),
            "empty slab list must fail"
        );
        let mesh =
            build_chaos_support_slabs_mesh("/Game/Test/SM_ChaosSupport", "SM_ChaosSupport", &slabs)
                .unwrap();
        assert_eq!(mesh.body_setup.collision_profile, "BlockAll");
        assert_eq!(mesh.body_setup.box_elems.len(), 2);
        assert!(mesh.bounds.box_extent[0] >= 900.0);
        assert!(mesh.bounds.box_extent[1] >= 550.0);

        let (uasset, uexp) = mesh.to_bytes().unwrap();
        let rt = StaticMeshAsset::from_bytes(&uasset, &uexp).unwrap();
        assert_eq!(rt.body_setup.collision_profile, "BlockAll");
        assert_eq!(rt.body_setup.box_elems.len(), 2);
        assert_eq!(rt.body_setup.box_elems[0].x, 1_000.0);
        assert_eq!(rt.body_setup.box_elems[0].y, 800.0);
        assert_eq!(rt.body_setup.box_elems[0].z, 50.0);
        assert_eq!(rt.body_setup.box_elems[0].center, [0.0, 0.0, -25.0]);
        assert_eq!(rt.body_setup.box_elems[1].rotation, [0.0, 90.0, 0.0]);
        assert_eq!(rt.lods[0].sections, []);

        let tmp = std::env::temp_dir().join("ue_asset_chaos_support_mesh_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Test/SM_ChaosSupport.uasset");
        mesh.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn material_import_class_emits_material_and_dedups_by_class() {
        let mut lb = StaticMeshLodBuilder::new(1);
        let v0 = lb.add_vertex(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0],
        );
        let v1 = lb.add_vertex(
            [100.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0],
        );
        let v2 = lb.add_vertex(
            [0.0, 100.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0],
        );
        lb.add_triangle(v0, v1, v2);
        lb.add_section(0, 0, 1, false, true);
        lb.add_section(1, 0, 1, false, true);
        lb.add_section(2, 0, 1, false, true);

        let mats = vec![
            StaticMeshMaterialRef {
                package_path: "/Game/Environments/RallyShared/Materials/M_Water".to_string(),
                asset_name: "M_Water".to_string(),
                slot_name: "WaterMat".to_string(),
                class_name: MaterialImportClass::Material,
            },
            StaticMeshMaterialRef {
                package_path: "/Game/Environments/RallyShared/Materials/M_Water".to_string(),
                asset_name: "M_Water".to_string(),
                slot_name: "WaterMatMic".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            StaticMeshMaterialRef {
                package_path: "/Game/Environments/RallyShared/Materials/M_Water".to_string(),
                asset_name: "M_Water".to_string(),
                slot_name: "WaterMatDup".to_string(),
                class_name: MaterialImportClass::Material,
            },
        ];
        let sm = StaticMeshAsset::new(
            "/Game/Test/SM_WaterImportClasses",
            "SM_WaterImportClasses",
            mats.clone(),
            vec![lb.build()],
            BodySetupAggGeom::default(),
        );
        let (uasset, uexp) = sm.to_bytes().unwrap();
        let hdr = UAssetHeader::parse(&uasset).unwrap();
        let pkg_imports: Vec<_> = hdr
            .imports
            .iter()
            .filter(|imp| {
                hdr.name_at(imp.class_name.0) == Some("Package")
                    && hdr.name_at(imp.object_name.0)
                        == Some("/Game/Environments/RallyShared/Materials/M_Water")
            })
            .collect();
        assert_eq!(pkg_imports.len(), 1, "shared package import must dedup");
        let mat_imports: Vec<_> = hdr
            .imports
            .iter()
            .filter(|imp| hdr.name_at(imp.object_name.0) == Some("M_Water"))
            .filter_map(|imp| hdr.name_at(imp.class_name.0))
            .collect();
        assert_eq!(
            mat_imports,
            vec!["Material", "MaterialInstanceConstant"],
            "distinct classes must not collide in dedup; duplicate Material must dedup"
        );
        let rt = StaticMeshAsset::from_bytes(&uasset, &uexp).unwrap();
        assert_eq!(rt.material_imports, mats);
    }

    #[test]
    fn multi_uv_colored_vertices_preserve_binormal_sign_and_section1_zero_color() {
        let mut lb = StaticMeshLodBuilder::new(2).with_full_precision_uvs(true);
        let sec0_color = [10u8, 80, 200, 255];
        let sec0_verts = [
            ([0.0, 0.0, 0.0], [[0.25f32, 0.75], [4.0, 8.0]]),
            ([100.0, 0.0, 0.0], [[0.5, 0.75], [5.0, 8.0]]),
            ([0.0, 100.0, 0.0], [[0.25, 0.5], [4.0, 7.0]]),
        ];
        let sec0: Vec<u32> = sec0_verts
            .into_iter()
            .map(|(p, uvs)| {
                lb.add_vertex_multi_uv_colored(
                    p,
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    -1.0,
                    &uvs,
                    sec0_color,
                )
            })
            .collect();
        lb.add_triangle(sec0[0], sec0[1], sec0[2]);
        lb.add_section(0, 0, 1, true, true);

        let sec1_color = [0u8, 0, 0, 0];
        let sec1_verts = [
            ([200.0, 0.0, 1.0], [[0.125f32, 0.375], [1.5, 2.5]]),
            ([300.0, 0.0, 1.0], [[0.625, 0.375], [2.5, 2.5]]),
            ([200.0, 100.0, 1.0], [[0.125, 0.875], [1.5, 3.5]]),
        ];
        let sec1: Vec<u32> = sec1_verts
            .into_iter()
            .map(|(p, uvs)| {
                lb.add_vertex_multi_uv_colored(
                    p,
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    1.0,
                    &uvs,
                    sec1_color,
                )
            })
            .collect();
        lb.add_triangle(sec1[0], sec1[1], sec1[2]);
        lb.add_section(1, 3, 1, false, true);

        let mats = ["Terrain", "Road"]
            .into_iter()
            .map(|slot| StaticMeshMaterialRef {
                package_path: format!("/Game/Test/Materials/MI_{slot}"),
                asset_name: format!("MI_{slot}"),
                slot_name: slot.to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            })
            .collect();
        let sm = StaticMeshAsset::new(
            "/Game/Test/SM_MultiUvColored",
            "SM_MultiUvColored",
            mats,
            vec![lb.build()],
            BodySetupAggGeom::default(),
        );
        let (uasset, uexp) = sm.to_bytes().unwrap();
        let rt = StaticMeshAsset::from_bytes(&uasset, &uexp).unwrap();
        let lod = &rt.lods[0];
        assert_eq!(lod.num_tex_coords, 2);
        assert!(lod.use_full_precision_uvs);
        assert_eq!(lod.colors.len(), 6);
        for (i, (expected_sign, expected_col)) in [(-1.0f32, sec0_color), (1.0f32, sec1_color)]
            .into_iter()
            .flat_map(|pair| std::iter::repeat_n(pair, 3))
            .enumerate()
        {
            let (_, sign) = unpack_normal(lod.tangents_z[i]);
            assert!(
                (sign - expected_sign).abs() < 1e-4,
                "vertex {i} binormal_sign expected {expected_sign}, got {sign}"
            );
            assert_eq!(lod.colors[i], expected_col);
        }
        assert_eq!(lod.uvs[0], sec0_verts[0].1);
        assert_eq!(lod.uvs[3], sec1_verts[0].1);
    }
}
