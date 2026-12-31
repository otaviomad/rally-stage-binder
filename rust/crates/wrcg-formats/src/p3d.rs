use anyhow::{Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use glam::{Mat3, Mat4, Vec3};
use half::f16;
use std::collections::BTreeMap;

use crate::material::{MaterialClassificationInput, classify_material};
pub use crate::material::{WrcgMaterialClass, WrcgPbrMetadata};
use crate::prm::{KT_UV_SCALE, parse_physx_nxs_mesh};
use crate::riff::{RiffChunk, parse_riff_container};
use crate::values::resolve_data_uri;

// ---------------------------------------------------------------------------
// .PSI (Scene Instance: links a .P3D mesh with node -> .PMA material bindings)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PsiFile {
    pub p3d_path: String,
    /// Map from P3D node name (e.g. `Balloon`, `Balloon_LOD1`) to slot-0 `.PMA` material path.
    pub material_bindings: BTreeMap<String, String>,
    /// Ordered per-slot `.PMA` material paths for each P3D node name (preserves multi-material
    /// props such as `FLAG_01_METAL_BE.PSI` where slot 0 is the flag cloth and slot 1 is the pole).
    pub material_bindings_by_slot: BTreeMap<String, Vec<String>>,
}

/// Parse a KT Engine `.PSI` (`RIFF`/`PA__`, `Head`/`SCENINSTENDI`, `SIHe`) file.
pub fn read_psi(raw: &[u8]) -> Result<PsiFile> {
    let (form, top) = parse_riff_container(raw)?;
    if &form != b"PA__" {
        bail!(
            "Invalid .PSI RIFF form '{}'",
            String::from_utf8_lossy(&form)
        );
    }
    let sihe = top
        .iter()
        .find(|c| c.id_str() == "SIHe")
        .ok_or_else(|| anyhow::anyhow!("Missing SIHe chunk in .PSI"))?;
    let b = sihe.payload(raw);
    if b.len() < 6 {
        bail!("Truncated .PSI SIHe chunk");
    }

    let mut pos = 2usize; // u16 version (typically 3)
    let p3d_len = LittleEndian::read_u32(&b[pos..pos + 4]) as usize;
    pos += 4;
    if pos + p3d_len > b.len() {
        bail!("Truncated .PSI P3D path");
    }
    let p3d_path = String::from_utf8_lossy(&b[pos..pos + p3d_len]).into_owned();
    pos += p3d_len;

    let mut material_bindings = BTreeMap::new();
    let mut material_bindings_by_slot: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if pos + 4 <= b.len() {
        let n_entries = LittleEndian::read_u32(&b[pos..pos + 4]) as usize;
        pos += 4;
        for _ in 0..n_entries {
            if pos + 6 > b.len() {
                break;
            }
            let _entry_ver = LittleEndian::read_u16(&b[pos..pos + 2]);
            pos += 2;
            let nlen = LittleEndian::read_u32(&b[pos..pos + 4]) as usize;
            pos += 4;
            if pos + nlen + 4 > b.len() {
                break;
            }
            let node_name = String::from_utf8_lossy(&b[pos..pos + nlen]).into_owned();
            pos += nlen;

            let mlen = LittleEndian::read_u32(&b[pos..pos + 4]) as usize;
            pos += 4;
            if pos + mlen > b.len() {
                break;
            }
            let pma_path = String::from_utf8_lossy(&b[pos..pos + mlen]).into_owned();
            pos += mlen;
            // Read optional slot index (u32) from entry tail before the 0xCDAB sentinel.
            let slot_idx = if pos + 4 <= b.len() {
                LittleEndian::read_u32(&b[pos..pos + 4]) as usize
            } else {
                0
            };
            let slots = material_bindings_by_slot
                .entry(node_name.clone())
                .or_default();
            if slot_idx < 32 {
                if slots.len() <= slot_idx {
                    slots.resize(slot_idx + 1, String::new());
                }
                slots[slot_idx].clone_from(&pma_path);
            } else {
                slots.push(pma_path.clone());
            }
            // Keep slot 0 (first binding) in `material_bindings` so multi-slot nodes don't overwrite slot 0.
            material_bindings.entry(node_name).or_insert(pma_path);

            // Skip per-entry tail until the 0xCDAB sentinel (typically slot u32 + flag u8 + 0xCD 0xAB).
            if let Some(rel) = b[pos..].windows(2).position(|w| w == [0xCD, 0xAB]) {
                pos += rel + 2;
            } else {
                break;
            }
        }
    }

    Ok(PsiFile {
        p3d_path,
        material_bindings,
        material_bindings_by_slot,
    })
}

// ---------------------------------------------------------------------------
// .PMA (KT Engine Material Asset: UNDEFINDENDI header + switches + parameters)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum PmaParam {
    Int(u32),
    Float(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Texture(String),
}

#[derive(Debug, Clone)]
pub struct PmaMaterial {
    pub version: u16,
    pub name: String,
    pub effect: String,
    pub has_blend: bool,
    pub blend_bytes: [u8; 5],
    pub switches: BTreeMap<String, u32>,
    pub params: BTreeMap<String, PmaParam>,
}

impl PmaMaterial {
    #[must_use]
    pub fn texture_param(&self, key: &str) -> Option<&str> {
        match self.params.get(key) {
            Some(PmaParam::Texture(s)) if !s.is_empty() => Some(s.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn float_param(&self, key: &str) -> Option<f32> {
        match self.params.get(key) {
            Some(PmaParam::Float(v)) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub fn vec4_param(&self, key: &str) -> Option<[f32; 4]> {
        match self.params.get(key) {
            Some(PmaParam::Vec4(v)) => Some(*v),
            Some(PmaParam::Vec3([r, g, b])) => Some([*r, *g, *b, 1.0]),
            _ => None,
        }
    }

    #[must_use]
    pub fn diffuse_map(&self) -> Option<&str> {
        self.texture_param("DiffuseMap")
            .or_else(|| self.texture_param("MaterialWorldMap"))
            .or_else(|| self.texture_param("MaterialMap1"))
    }

    #[must_use]
    pub fn normal_map(&self) -> Option<&str> {
        self.texture_param("NormalMap")
            .or_else(|| self.texture_param("NormalWorldMap"))
            .or_else(|| self.texture_param("NormalMap1"))
    }

    #[must_use]
    pub fn structure_map(&self) -> Option<&str> {
        self.texture_param("StructureMap")
            .or_else(|| self.texture_param("MaterialIORWorldMap"))
            .or_else(|| self.texture_param("MaterialIORMap1"))
    }

    /// Alias for [`Self::structure_map`] returning the `_IOR` (`StructureMap`/`MaterialIORWorldMap`) path.
    #[must_use]
    pub fn ior_map(&self) -> Option<&str> {
        self.structure_map()
    }

    /// Optional emissive / self-illumination map (`_EMI`).
    #[must_use]
    pub fn emissive_map(&self) -> Option<&str> {
        self.texture_param("SelfIllumMap")
            .or_else(|| self.texture_param("EmissiveMap"))
    }

    /// Optional separate alpha cutout mask (`AlphaMap`, e.g. `*_LEAVES_ALPHA.PTX`).
    #[must_use]
    pub fn alpha_map(&self) -> Option<&str> {
        self.texture_param("AlphaMap")
    }

    /// RGBA base tint (`DiffuseColor`), defaulting to opaque white `[1, 1, 1, 1]`.
    #[must_use]
    pub fn tint_rgba(&self) -> [f32; 4] {
        self.vec4_param("DiffuseColor")
            .unwrap_or([1.0, 1.0, 1.0, 1.0])
    }

    /// UV scale and offset `(su, sv, ou, ov)` from `TileUV` (never world-space `Tiling`).
    #[must_use]
    pub fn uv_tiling(&self) -> [f32; 4] {
        if let Some(val) = self.params.get("TileUV") {
            match *val {
                PmaParam::Vec4(v) => return v,
                PmaParam::Vec2([su, sv]) => return [su, sv, 0.0, 0.0],
                PmaParam::Float(s) => return [s, s, 0.0, 0.0],
                _ => {}
            }
        }
        [1.0, 1.0, 0.0, 0.0]
    }

    /// True when `.PMA` enables Houdini full-sphere Voronoi billboard normals (`Use BBNRM`).
    #[must_use]
    pub fn use_bbnrm(&self) -> bool {
        self.switches.get("Use BBNRM").copied().unwrap_or(0) != 0
            || self.switches.get("BBNRM").copied().unwrap_or(0) != 0
    }

    #[must_use]
    pub fn is_alpha_tested(&self) -> bool {
        self.switches.get("Use AlphaTest").copied().unwrap_or(0) != 0
            || self.switches.get("AlphaTest").copied().unwrap_or(0) != 0
    }

    fn has_two_sided_switch(&self) -> bool {
        self.switches.get("TwoSided").copied().unwrap_or(0) != 0
            || self.switches.get("DoubleSided").copied().unwrap_or(0) != 0
            || self.switches.get("Use TwoSided").copied().unwrap_or(0) != 0
            || self.switches.get("NoBackfaceCulling").copied().unwrap_or(0) != 0
    }

    /// True when this material requires two-sided rendering (explicit switch, alpha-tested cutout, or foliage).
    #[must_use]
    pub fn is_two_sided(&self) -> bool {
        self.has_two_sided_switch()
            || self.is_alpha_tested()
            || self.material_class().is_two_sided_default()
    }

    /// Classify this `.PMA` effect/material into a semantic [`WrcgMaterialClass`].
    #[must_use]
    pub fn material_class(&self) -> WrcgMaterialClass {
        let self_illum_enabled = self.switches.get("Use SelfIllumMap").copied().unwrap_or(0) != 0
            || self.switches.get("Use SelfIllum").copied().unwrap_or(0) != 0;
        let self_illum_strength = self.float_param("SelfIllum").unwrap_or(0.0);
        classify_material(&MaterialClassificationInput {
            shader: &self.effect,
            name: &self.name,
            diffuse_map: self.diffuse_map(),
            secondary_map: self.texture_param("MaterialMap1"),
            emissive_map: self.emissive_map(),
            self_illum_strength,
            self_illum_enabled,
            alpha_tested: self.is_alpha_tested(),
            two_sided_switch: self.has_two_sided_switch(),
        })
    }

    /// Extract the full semantic PBR metadata bundle for ACR 0.7 material compilation.
    #[must_use]
    pub fn pbr_metadata(&self) -> WrcgPbrMetadata<'_> {
        let class = self.material_class();
        let alpha_tested = self.is_alpha_tested();
        let two_sided = self.has_two_sided_switch() || alpha_tested || class.is_two_sided_default();
        WrcgPbrMetadata {
            class,
            diffuse_map: self.diffuse_map(),
            normal_map: self.normal_map(),
            ior_map: self.ior_map(),
            emissive_map: self.emissive_map(),
            tint_rgba: self.tint_rgba(),
            uv_tiling: self.uv_tiling(),
            alpha_tested,
            two_sided,
        }
    }
}

/// Parse a KT Engine `.PMA` (`UNDEFINDENDI`) material file.
pub fn read_pma(raw: &[u8]) -> Result<PmaMaterial> {
    if raw.len() < 36 || &raw[0..12] != b"UNDEFINDENDI" {
        bail!("Invalid .PMA header (expected 'UNDEFINDENDI')");
    }
    let mut pos = 30usize;
    let version = LittleEndian::read_u16(&raw[pos..pos + 2]);
    pos += 2;

    let nlen = LittleEndian::read_u32(&raw[pos..pos + 4]) as usize;
    pos += 4;
    if pos + nlen + 5 > raw.len() {
        bail!("Truncated .PMA name");
    }
    let name = String::from_utf8_lossy(&raw[pos..pos + nlen]).into_owned();
    pos += nlen;

    let has_blend = raw[pos] != 0;
    pos += 1;
    let mut blend_bytes = [0u8; 5];
    if has_blend {
        if pos + 5 > raw.len() {
            bail!("Truncated .PMA blend state");
        }
        blend_bytes.copy_from_slice(&raw[pos..pos + 5]);
        pos += 5;
    }

    if pos + 8 > raw.len() {
        bail!("Truncated .PMA effect header");
    }
    let _extra_flags = LittleEndian::read_u32(&raw[pos..pos + 4]);
    pos += 4;
    let elen = LittleEndian::read_u32(&raw[pos..pos + 4]) as usize;
    pos += 4;
    if pos + elen + 4 > raw.len() {
        bail!("Truncated .PMA effect path");
    }
    let effect = String::from_utf8_lossy(&raw[pos..pos + elen]).into_owned();
    pos += elen;

    let switches = parse_pma_switches(raw, &mut pos)?;
    let params = parse_pma_params(raw, &mut pos)?;

    Ok(PmaMaterial {
        version,
        name,
        effect,
        has_blend,
        blend_bytes,
        switches,
        params,
    })
}

fn parse_pma_switches(raw: &[u8], pos: &mut usize) -> Result<BTreeMap<String, u32>> {
    let n_switches = LittleEndian::read_u32(&raw[*pos..*pos + 4]) as usize;
    *pos += 4;
    let mut switches = BTreeMap::new();
    for _ in 0..n_switches {
        if *pos + 4 > raw.len() {
            bail!("Truncated .PMA switch key len");
        }
        let klen = LittleEndian::read_u32(&raw[*pos..*pos + 4]) as usize;
        *pos += 4;
        if *pos + klen + 12 > raw.len() {
            bail!("Truncated .PMA switch entry");
        }
        let key = String::from_utf8_lossy(&raw[*pos..*pos + klen]).into_owned();
        *pos += klen;
        let _u0 = LittleEndian::read_u32(&raw[*pos..*pos + 4]);
        let val = LittleEndian::read_u32(&raw[*pos + 4..*pos + 8]);
        let _u2 = LittleEndian::read_u32(&raw[*pos + 8..*pos + 12]);
        *pos += 12;
        switches.insert(key, val);
    }
    Ok(switches)
}

fn parse_pma_params(raw: &[u8], pos: &mut usize) -> Result<BTreeMap<String, PmaParam>> {
    if *pos + 4 > raw.len() {
        bail!("Truncated .PMA param count");
    }
    let n_params = LittleEndian::read_u32(&raw[*pos..*pos + 4]) as usize;
    *pos += 4;
    let mut params = BTreeMap::new();
    for _ in 0..n_params {
        if *pos + 4 > raw.len() {
            bail!("Truncated .PMA param key len");
        }
        let klen = LittleEndian::read_u32(&raw[*pos..*pos + 4]) as usize;
        *pos += 4;
        if *pos + klen + 4 > raw.len() {
            bail!("Truncated .PMA param header");
        }
        let key = String::from_utf8_lossy(&raw[*pos..*pos + klen]).into_owned();
        *pos += klen;
        let ptype = LittleEndian::read_u32(&raw[*pos..*pos + 4]);
        *pos += 4;
        let val = parse_pma_param_value(raw, pos, &key, ptype)?;
        params.insert(key, val);
    }
    Ok(params)
}

fn parse_pma_param_value(raw: &[u8], pos: &mut usize, key: &str, ptype: u32) -> Result<PmaParam> {
    let val = match ptype {
        0 | 1 => {
            if *pos + 4 > raw.len() {
                bail!("Truncated .PMA int param '{key}'");
            }
            let v = LittleEndian::read_u32(&raw[*pos..*pos + 4]);
            *pos += 4;
            PmaParam::Int(v)
        }
        // 2 = 2D texture, 3 = 3D/LUT texture, 4 = cubemap texture
        2..=4 => {
            if *pos + 4 > raw.len() {
                bail!("Truncated .PMA string len for '{key}'");
            }
            let vlen = LittleEndian::read_u32(&raw[*pos..*pos + 4]) as usize;
            *pos += 4;
            if *pos + vlen > raw.len() {
                bail!("Truncated .PMA string value for '{key}'");
            }
            let s = String::from_utf8_lossy(&raw[*pos..*pos + vlen]).into_owned();
            *pos += vlen;
            PmaParam::Texture(s)
        }
        5 => {
            if *pos + 4 > raw.len() {
                bail!("Truncated .PMA float param '{key}'");
            }
            let v = LittleEndian::read_f32(&raw[*pos..*pos + 4]);
            *pos += 4;
            PmaParam::Float(v)
        }
        6 => {
            if *pos + 8 > raw.len() {
                bail!("Truncated .PMA vec2 param '{key}'");
            }
            let v = [
                LittleEndian::read_f32(&raw[*pos..*pos + 4]),
                LittleEndian::read_f32(&raw[*pos + 4..*pos + 8]),
            ];
            *pos += 8;
            PmaParam::Vec2(v)
        }
        7 => {
            if *pos + 12 > raw.len() {
                bail!("Truncated .PMA vec3 param '{key}'");
            }
            let v = [
                LittleEndian::read_f32(&raw[*pos..*pos + 4]),
                LittleEndian::read_f32(&raw[*pos + 4..*pos + 8]),
                LittleEndian::read_f32(&raw[*pos + 8..*pos + 12]),
            ];
            *pos += 12;
            PmaParam::Vec3(v)
        }
        8 => {
            if *pos + 16 > raw.len() {
                bail!("Truncated .PMA vec4 param '{key}'");
            }
            let v = [
                LittleEndian::read_f32(&raw[*pos..*pos + 4]),
                LittleEndian::read_f32(&raw[*pos + 4..*pos + 8]),
                LittleEndian::read_f32(&raw[*pos + 8..*pos + 12]),
                LittleEndian::read_f32(&raw[*pos + 12..*pos + 16]),
            ];
            *pos += 16;
            PmaParam::Vec4(v)
        }
        other => bail!("Unsupported .PMA param type {other} for '{key}'"),
    };
    Ok(val)
}

// ---------------------------------------------------------------------------
// .P3D (Prop 3D Model: GeHe/GHda vertex heap, MeLi meshes, Nods, Skin, PhAc)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct P3dSkinWeight {
    pub bone_indices: [u8; 4],
    pub weights: [u8; 4],
}

#[derive(Debug, Clone)]
pub struct P3dSkinBone {
    pub name: String,
    pub inv_bind_matrix: Mat4,
}

#[derive(Debug, Clone)]
pub struct P3dSkinCluster {
    pub mesh_name: String,
    pub bones: Vec<P3dSkinBone>,
}

#[derive(Debug, Clone)]
pub struct P3dSubmesh {
    pub formats: Vec<String>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub normal_w: Vec<f32>,
    pub tangents_raw: Vec<[u8; 4]>,
    pub uv0: Vec<[f32; 2]>,
    pub uv1: Vec<[f32; 2]>,
    pub skin_weights: Vec<P3dSkinWeight>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct P3dMesh {
    pub name: String,
    pub bbox_min: Vec3,
    pub bbox_max: Vec3,
    pub submeshes: Vec<P3dSubmesh>,
}

#[derive(Debug, Clone)]
pub enum P3dPhysShapeKind {
    Box {
        half_extents: [f32; 3],
    },
    Capsule {
        half_height: f32,
        radius: f32,
    },
    Convex {
        vertices: Vec<[f32; 3]>,
    },
    TriangleMesh {
        positions: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        tri_materials: Vec<u16>,
    },
    Unknown {
        shape_type: u32,
    },
}

#[derive(Debug, Clone)]
pub struct P3dPhysShape {
    pub name: String,
    pub local_matrix: Mat4,
    pub skin_width: f32,
    pub kind: P3dPhysShapeKind,
}

/// Oriented intact local-space box primitive derived from a `.P3D` `PhAc` shape
/// (`Box`, `Convex` AABB, or `Capsule` bounding box), excluding fractured `_BREAK` debris.
/// Coordinates are in model-local WRCG meters (`Z`-up, right-handed).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct P3dLocalBox {
    /// Box center and orientation in model-local WRCG meters.
    pub local_transform: Mat4,
    /// Positive half-extents `[hx, hy, hz]` in meters in `local_transform`'s local axes.
    pub half_extents: [f32; 3],
}

/// True when a `.P3D` node or `PhAc` shape name represents fractured debris
/// (`_BREAK`, `_BROKEN`, or `DEBRIS`) rather than the intact prop geometry.
#[must_use]
pub fn is_broken_debris_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    up.contains("_BREAK") || up.contains("_BROKEN") || up.contains("DEBRIS")
}

/// Compute the finite AABB `(min, max)` of a `PhAc` convex vertex cloud (requiring `>= 4` finite points).
pub(crate) fn convex_vertices_aabb(vertices: &[[f32; 3]]) -> Option<(Vec3, Vec3)> {
    let mut vmin = Vec3::splat(f32::INFINITY);
    let mut vmax = Vec3::splat(f32::NEG_INFINITY);
    let mut count = 0usize;
    for &v in vertices {
        let p = Vec3::from_array(v);
        if p.is_finite() {
            vmin = vmin.min(p);
            vmax = vmax.max(p);
            count += 1;
        }
    }
    (count >= 4 && vmin.is_finite() && vmax.is_finite()).then_some((vmin, vmax))
}

/// Convert intact non-`BREAK` `PhAc` shapes (already transformed into model-local space) into
/// oriented [`P3dLocalBox`] primitives suitable for UE 5.6 `FKBoxElem` generation.
/// Converts `Box`, `Convex` (tight AABB in shape-local frame), and `Capsule` (bounding box);
/// skips fractured `_BREAK`/`_BROKEN`/`DEBRIS` shapes and `TriangleMesh` / `Unknown` shapes.
#[must_use]
pub fn extract_intact_local_boxes(shapes: &[P3dPhysShape]) -> Vec<P3dLocalBox> {
    let mut out = Vec::new();
    for shape in shapes {
        if is_broken_debris_name(&shape.name) {
            continue;
        }
        let local_box = match &shape.kind {
            P3dPhysShapeKind::Box { half_extents } => {
                let half = Vec3::from_array(*half_extents);
                (half.is_finite() && (0.02..=150.0).contains(&half.max_element())).then_some(
                    P3dLocalBox {
                        local_transform: shape.local_matrix,
                        half_extents: [half.x.max(0.01), half.y.max(0.01), half.z.max(0.01)],
                    },
                )
            }
            P3dPhysShapeKind::Convex { vertices } => {
                convex_vertices_aabb(vertices).and_then(|(vmin, vmax)| {
                    let half = (vmax - vmin) * 0.5;
                    (half.is_finite() && (0.02..=150.0).contains(&half.max_element())).then(|| {
                        let center = (vmin + vmax) * 0.5;
                        P3dLocalBox {
                            local_transform: shape.local_matrix * Mat4::from_translation(center),
                            half_extents: [half.x.max(0.01), half.y.max(0.01), half.z.max(0.01)],
                        }
                    })
                })
            }
            P3dPhysShapeKind::Capsule {
                half_height,
                radius,
            } => {
                let total_half_z = half_height.abs() + radius.abs();
                let r = radius.abs();
                (r.is_finite()
                    && total_half_z.is_finite()
                    && (0.02..=150.0).contains(&total_half_z.max(r)))
                .then_some(P3dLocalBox {
                    local_transform: shape.local_matrix,
                    half_extents: [r.max(0.01), r.max(0.01), total_half_z.max(0.01)],
                })
            }
            P3dPhysShapeKind::TriangleMesh { .. } | P3dPhysShapeKind::Unknown { .. } => None,
        };
        if let Some(b) = local_box {
            out.push(b);
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct P3dNode {
    pub name: String,
    pub local: Mat4,
    pub world: Mat4,
    pub parent: Option<usize>,
    pub depth: usize,
    pub mesh_index: Option<u32>,
    pub phys_shapes: Vec<P3dPhysShape>,
}

/// A single LOD0 render mesh section extracted from a `.P3D` model and `.PSI` material bindings,
/// with vertex positions and normals already transformed into the prop's model-local WRCG space
/// (`node.world`).
#[derive(Debug, Clone)]
pub struct P3dRenderSection {
    pub node_name: String,
    /// Normalized uppercase `.PMA` virtual path from `.PSI` `material_bindings`, when bound.
    pub pma_path: Option<String>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uv0: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct P3dModel {
    pub heap_size: usize,
    pub meshes: Vec<P3dMesh>,
    pub nodes: Vec<P3dNode>,
    pub lod_distances: Vec<f32>,
    pub skins: Vec<P3dSkinCluster>,
}

impl P3dModel {
    /// Extract all visible LOD0 render sections with each node's `world` transform baked into
    /// model-local WRCG space, using single-slot `node_name -> .PMA` bindings.
    #[must_use]
    pub fn extract_lod0_render_sections(
        &self,
        psi_bindings: &BTreeMap<String, String>,
    ) -> Vec<P3dRenderSection> {
        let slotted: BTreeMap<String, Vec<String>> = psi_bindings
            .iter()
            .map(|(k, v)| (k.clone(), vec![v.clone()]))
            .collect();
        self.extract_lod_render_sections(0, &slotted)
    }

    /// Extract visible render sections for a specific LOD level (`0` = full detail, `1..=4` =
    /// `_LOD1.._LOD4`), binding each submesh slot (`0, 1, ...`) to its exact per-slot `.PMA` from
    /// [`PsiFile::material_bindings_by_slot`]. Filters out `_COL`, `$PHYS`, `_SHADOW`, `_PROXY`,
    /// and fractured `*_Break` sibling nodes whenever an intact `*_OK` node is present.
    #[must_use]
    pub fn extract_lod_render_sections(
        &self,
        lod_level: u8,
        psi_bindings_by_slot: &BTreeMap<String, Vec<String>>,
    ) -> Vec<P3dRenderSection> {
        let has_intact_ok = self.nodes.iter().any(|n| {
            n.mesh_index.is_some()
                && !is_aux_non_visual_node_name(&n.name)
                && is_intact_ok_node_name(&n.name)
        });
        let lod_tag = format!("_LOD{lod_level}");

        let mut sections = Vec::new();
        for (node_idx, node) in self.nodes.iter().enumerate() {
            let Some(mesh_idx) = node.mesh_index.map(|i| i as usize) else {
                continue;
            };
            let Some(mesh) = self.meshes.get(mesh_idx) else {
                continue;
            };
            if self.node_or_ancestor_is_aux(node_idx) {
                continue;
            }
            if has_intact_ok && is_fractured_break_node_name(&node.name) {
                continue;
            }
            let matches_lod = if lod_level == 0 {
                !self.node_or_ancestor_has_sub_lod(node_idx)
            } else {
                node.name.to_ascii_uppercase().contains(&lod_tag)
            };
            if !matches_lod {
                continue;
            }
            let slots = resolve_node_pma_slots(self, node_idx, psi_bindings_by_slot);
            append_transformed_mesh_sections(node, mesh, slots.as_deref(), &mut sections);
        }

        // Fallback for LOD0 only: if all mesh-bearing nodes were filtered out on an unusual prop,
        // emit the first non-physics mesh node so valid props never vanish silently.
        if lod_level == 0 && sections.is_empty() {
            for (node_idx, node) in self.nodes.iter().enumerate() {
                let Some(mesh_idx) = node.mesh_index.map(|i| i as usize) else {
                    continue;
                };
                let Some(mesh) = self.meshes.get(mesh_idx) else {
                    continue;
                };
                if is_physics_or_col_node_name(&node.name) {
                    continue;
                }
                let slots = resolve_node_pma_slots(self, node_idx, psi_bindings_by_slot);
                append_transformed_mesh_sections(node, mesh, slots.as_deref(), &mut sections);
                if !sections.is_empty() {
                    break;
                }
            }
        }
        sections
    }

    /// Return all intact non-`BREAK` `PhAc` shapes transformed into model-local WRCG space,
    /// excluding any shape whose own name or owning node/ancestor name is fractured debris.
    #[must_use]
    pub fn intact_phys_shapes(&self) -> Vec<P3dPhysShape> {
        let mut out = Vec::new();
        for (node_idx, node) in self.nodes.iter().enumerate() {
            if self.node_or_ancestor_is_broken(node_idx) {
                continue;
            }
            for shape in &node.phys_shapes {
                if is_broken_debris_name(&shape.name) {
                    continue;
                }
                out.push(P3dPhysShape {
                    name: shape.name.clone(),
                    local_matrix: node.world * shape.local_matrix,
                    skin_width: shape.skin_width,
                    kind: shape.kind.clone(),
                });
            }
        }
        out
    }

    /// Return intact non-`BREAK` oriented local-space boxes derived from `PhAc` shapes.
    #[must_use]
    pub fn intact_local_boxes(&self) -> Vec<P3dLocalBox> {
        extract_intact_local_boxes(&self.intact_phys_shapes())
    }

    fn node_or_ancestor_is_broken(&self, node_idx: usize) -> bool {
        let mut cur = Some(node_idx);
        for _ in 0..32 {
            let Some(idx) = cur else {
                break;
            };
            let node = &self.nodes[idx];
            if is_broken_debris_name(&node.name) {
                return true;
            }
            cur = node.parent;
        }
        false
    }

    fn node_or_ancestor_is_aux(&self, node_idx: usize) -> bool {
        let mut cur = Some(node_idx);
        for _ in 0..32 {
            let Some(idx) = cur else {
                break;
            };
            let node = &self.nodes[idx];
            if is_aux_non_visual_node_name(&node.name) {
                return true;
            }
            cur = node.parent;
        }
        false
    }

    fn node_or_ancestor_has_sub_lod(&self, node_idx: usize) -> bool {
        let mut cur = Some(node_idx);
        for _ in 0..32 {
            let Some(idx) = cur else {
                break;
            };
            let node = &self.nodes[idx];
            if is_sub_lod_node_name(&node.name) {
                return true;
            }
            cur = node.parent;
        }
        false
    }
}

fn is_physics_or_col_node_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    up.contains("$PHYS")
        || up.contains("$COL")
        || up.ends_with("_COL")
        || up.contains("_COL_")
        || up.contains("COLLISION")
}

fn is_aux_non_visual_node_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    is_physics_or_col_node_name(&up)
        || ["_SHADOW", "_PROXY", "_OCCLUDER", "_IMPOSTOR"]
            .iter()
            .any(|tag| up.contains(tag))
}

fn is_sub_lod_node_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    ["_LOD1", "_LOD2", "_LOD3", "_LOD4", "_LOD5"]
        .iter()
        .any(|tag| up.contains(tag))
}

fn is_intact_ok_node_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    up.ends_with("_OK") || up.contains("_OK_")
}

fn is_fractured_break_node_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    up.ends_with("_BREAK") || up.contains("_BREAK_") || up.ends_with("BREAK")
}

fn resolve_node_pma_slots(
    model: &P3dModel,
    node_idx: usize,
    psi_bindings: &BTreeMap<String, Vec<String>>,
) -> Option<Vec<String>> {
    if psi_bindings.is_empty() {
        return None;
    }
    let node_name = &model.nodes[node_idx].name;
    let raw_slots = psi_bindings
        .get(node_name)
        .or_else(|| {
            psi_bindings
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(node_name))
                .map(|(_, v)| v)
        })
        .or_else(|| {
            let stripped = strip_lod_suffix(node_name)?;
            psi_bindings
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(stripped))
                .map(|(_, v)| v)
        })
        .or_else(|| {
            let p_idx = model.nodes[node_idx].parent?;
            let pname = &model.nodes[p_idx].name;
            psi_bindings
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(pname))
                .map(|(_, v)| v)
        })
        .or_else(|| {
            (psi_bindings.len() == 1)
                .then(|| psi_bindings.values().next())
                .flatten()
        })?;
    Some(
        raw_slots
            .iter()
            .map(|raw| {
                if raw.is_empty() {
                    String::new()
                } else {
                    resolve_data_uri(raw).to_ascii_uppercase()
                }
            })
            .collect(),
    )
}

fn strip_lod_suffix(name: &str) -> Option<&str> {
    let up = name.to_ascii_uppercase();
    for suffix in ["_LOD0", "_LOD1", "_LOD2", "_LOD3", "_LOD4", "_LOD5"] {
        if up.ends_with(suffix) {
            return Some(&name[..name.len() - suffix.len()]);
        }
    }
    None
}

fn append_transformed_mesh_sections(
    node: &P3dNode,
    mesh: &P3dMesh,
    pma_slots: Option<&[String]>,
    out: &mut Vec<P3dRenderSection>,
) {
    let linear = Mat3::from_mat4(node.world);
    let det = linear.determinant();
    let flip_winding = det < 0.0;
    let normal_mat = if det.abs() > 1e-8 {
        linear.inverse().transpose()
    } else {
        linear
    };

    for (sub_idx, sub) in mesh.submeshes.iter().enumerate() {
        if sub.positions.is_empty() || sub.indices.len() < 3 {
            continue;
        }
        let pma_path = pma_slots
            .and_then(|slots| {
                slots
                    .get(sub_idx)
                    .filter(|s| !s.is_empty())
                    .or_else(|| slots.iter().find(|s| !s.is_empty()))
            })
            .cloned();
        let positions: Vec<[f32; 3]> = sub
            .positions
            .iter()
            .map(|&p| node.world.transform_point3(Vec3::from_array(p)).to_array())
            .collect();

        let mut indices = sub.indices.clone();
        if flip_winding {
            for tri in indices.as_chunks_mut::<3>().0 {
                tri.swap(1, 2);
            }
        }

        let normals = if sub.normals.len() == positions.len() {
            sub.normals
                .iter()
                .map(|&n| {
                    // `linear.inverse().transpose()` already keeps outward normals aligned with the
                    // winding-flipped triangle cross product when `det(node.world) < 0`
                    // because `(M b) x (M c) = det(M) * M^-T (b x c)`.
                    let v = normal_mat * Vec3::from_array(n);
                    v.normalize_or(Vec3::Z).to_array()
                })
                .collect()
        } else {
            compute_smooth_normals(&positions, &indices)
        };

        let uv0 = if sub.uv0.len() == positions.len() {
            sub.uv0.clone()
        } else {
            vec![[0.0, 0.0]; positions.len()]
        };

        out.push(P3dRenderSection {
            node_name: node.name.clone(),
            pma_path,
            positions,
            normals,
            uv0,
            indices,
        });
    }
}

fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
            let a = Vec3::from_array(positions[i0]);
            let b = Vec3::from_array(positions[i1]);
            let c = Vec3::from_array(positions[i2]);
            let fnrm = (b - a).cross(c - a);
            accum[i0] += fnrm;
            accum[i1] += fnrm;
            accum[i2] += fnrm;
        }
    }
    accum
        .into_iter()
        .map(|n| n.normalize_or(Vec3::Z).to_array())
        .collect()
}

/// Parse a KT Engine `.P3D` (`RIFF`/`PA__`, `SCENE___ENDI`) prop model including `GeHe`/`GHda`,
/// `MeLi` LOD meshes, `Nods` hierarchy, `Skin` bones/weights, `LODs`, and `PhAc` `PhysX` shapes.
pub fn read_p3d(raw: &[u8]) -> Result<P3dModel> {
    let (form, top) = parse_riff_container(raw)?;
    if &form != b"PA__" {
        bail!(
            "Invalid .P3D RIFF form '{}'",
            String::from_utf8_lossy(&form)
        );
    }

    // 1. Locate geometry heap (`LIST/GeHe` -> one or more `GHda` chunks; large meshes > 1 MiB
    // split the heap across multiple `1,048,576`-byte `GHda` chunks that must be concatenated).
    let mut ghda_buf = Vec::new();
    let mut ghda_single: &[u8] = &[];
    let mut ghda_count = 0usize;
    for chunk in &top {
        if chunk.form_str() == Some("GeHe") {
            for c in &chunk.children {
                if c.id_str() == "GHda" {
                    let payload = c.payload(raw);
                    if ghda_count == 0 {
                        ghda_single = payload;
                    } else {
                        if ghda_count == 1 {
                            ghda_buf.extend_from_slice(ghda_single);
                        }
                        ghda_buf.extend_from_slice(payload);
                    }
                    ghda_count += 1;
                }
            }
        }
    }
    let ghda: &[u8] = if ghda_count > 1 {
        &ghda_buf
    } else {
        ghda_single
    };

    // 2. Parse meshes (`LIST/MeLi`), scene nodes (`LIST/Nods`), skins (`Skin`), LOD distances (`LODs`)
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();
    let mut lod_distances = Vec::new();
    let mut skins = Vec::new();

    for chunk in &top {
        match chunk.id_str() {
            "LIST" if chunk.form_str() == Some("MeLi") => {
                meshes = parse_p3d_meli(raw, &chunk.children, ghda)?;
            }
            "LIST" if chunk.form_str() == Some("Nods") => {
                parse_p3d_nods(raw, chunk, None, 0, Mat4::IDENTITY, &mut nodes)?;
            }
            "LODs" => {
                lod_distances = parse_p3d_lods(chunk.payload(raw));
            }
            "Skin" => {
                skins = parse_p3d_skin(chunk.payload(raw));
            }
            _ => {}
        }
    }

    Ok(P3dModel {
        heap_size: ghda.len(),
        meshes,
        nodes,
        lod_distances,
        skins,
    })
}

fn parse_p3d_meli(raw: &[u8], kids: &[RiffChunk], ghda: &[u8]) -> Result<Vec<P3dMesh>> {
    let mut meshes = Vec::new();
    let mut i = 0usize;
    while i < kids.len() {
        if kids[i].id_str() == "MRsc" {
            let (name, bbox_min, bbox_max) = parse_mrsc(kids[i].payload(raw));
            let mut submeshes = Vec::new();
            i += 1;
            // Multi-material `.P3D` meshes (such as `FLAG_01_METAL.P3D`) emit one consecutive
            // `LIST/GeLi` chunk per material slot immediately after `MRsc`.
            while i < kids.len() && kids[i].form_str() == Some("GeLi") {
                submeshes.extend(parse_p3d_geli(raw, &kids[i].children, ghda)?);
                i += 1;
            }
            meshes.push(P3dMesh {
                name,
                bbox_min,
                bbox_max,
                submeshes,
            });
        } else {
            i += 1;
        }
    }
    Ok(meshes)
}

fn parse_mrsc(b: &[u8]) -> (String, Vec3, Vec3) {
    if b.len() < 6 {
        return (String::new(), Vec3::ZERO, Vec3::ZERO);
    }
    let nlen = LittleEndian::read_u32(&b[2..6]) as usize;
    let name = if 6 + nlen <= b.len() {
        String::from_utf8_lossy(&b[6..6 + nlen]).into_owned()
    } else {
        String::new()
    };
    let boff = 6 + nlen + 2; // u16 bbox version/flag
    let (bmin, bmax) = if boff + 24 <= b.len() {
        (
            Vec3::new(
                LittleEndian::read_f32(&b[boff..boff + 4]),
                LittleEndian::read_f32(&b[boff + 4..boff + 8]),
                LittleEndian::read_f32(&b[boff + 8..boff + 12]),
            ),
            Vec3::new(
                LittleEndian::read_f32(&b[boff + 12..boff + 16]),
                LittleEndian::read_f32(&b[boff + 16..boff + 20]),
                LittleEndian::read_f32(&b[boff + 20..boff + 24]),
            ),
        )
    } else {
        (Vec3::ZERO, Vec3::ZERO)
    };
    (name, bmin, bmax)
}

fn parse_p3d_geli(raw: &[u8], kids: &[RiffChunk], ghda: &[u8]) -> Result<Vec<P3dSubmesh>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < kids.len() {
        if kids[i].id_str() == "Geom" {
            let gb = kids[i].payload(raw);
            let mut formats = Vec::new();
            if gb.len() >= 10 {
                let n_fmt = LittleEndian::read_u32(&gb[6..10]) as usize;
                for k in 0..n_fmt {
                    let s = 10 + k * 4;
                    if s + 4 <= gb.len() {
                        formats.push(String::from_utf8_lossy(&gb[s..s + 4]).into_owned());
                    }
                }
            }
            if i + 1 < kids.len() && kids[i + 1].form_str() == Some("SGLi") {
                for sc in &kids[i + 1].children {
                    if sc.id_str() == "SuGe" {
                        out.push(parse_p3d_suge(sc.payload(raw), &formats, ghda)?);
                    }
                }
                i += 2;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    Ok(out)
}

fn parse_p3d_suge(sb: &[u8], formats: &[String], ghda: &[u8]) -> Result<P3dSubmesh> {
    if sb.len() < 10 {
        bail!("Truncated P3D SuGe chunk");
    }
    let n_verts = LittleEndian::read_u32(&sb[2..6]) as usize;
    let n_streams = LittleEndian::read_u32(&sb[6..10]) as usize;
    let streams_end = 10 + n_streams * 8;
    if streams_end + 8 > sb.len() {
        bail!("Truncated P3D SuGe stream descriptors");
    }

    let mut sub = P3dSubmesh {
        formats: formats.to_vec(),
        positions: Vec::new(),
        normals: Vec::new(),
        normal_w: Vec::new(),
        tangents_raw: Vec::new(),
        uv0: Vec::new(),
        uv1: Vec::new(),
        skin_weights: Vec::new(),
        indices: Vec::new(),
    };

    let has_uv1 = formats.iter().any(|f| f == "UV1_");
    for k in 0..n_streams {
        let base = 10 + k * 8;
        let tag = &sb[base..base + 4];
        let off = LittleEndian::read_u32(&sb[base + 4..base + 8]) as usize;
        decode_p3d_vertex_stream(tag, off, n_verts, has_uv1, ghda, &mut sub);
    }

    let n_tris = LittleEndian::read_u32(&sb[streams_end..streams_end + 4]) as usize;
    let idx_off = LittleEndian::read_u32(&sb[streams_end + 4..streams_end + 8]) as usize;
    sub.indices = decode_p3d_indices(ghda, idx_off, n_verts, n_tris * 3);
    Ok(sub)
}

fn decode_p3d_vertex_stream(
    tag: &[u8],
    off: usize,
    n_verts: usize,
    has_uv1: bool,
    ghda: &[u8],
    sub: &mut P3dSubmesh,
) {
    match tag {
        b"vpos" => {
            let end = off + n_verts * 12;
            if end <= ghda.len() {
                sub.positions = ghda[off..end]
                    .as_chunks::<12>()
                    .0
                    .iter()
                    .map(|b| {
                        [
                            LittleEndian::read_f32(&b[0..4]),
                            LittleEndian::read_f32(&b[4..8]),
                            LittleEndian::read_f32(&b[8..12]),
                        ]
                    })
                    .collect();
            }
        }
        b"vnor" => {
            let end = off + n_verts * 8;
            if end <= ghda.len() {
                sub.normals.reserve(n_verts);
                sub.normal_w.reserve(n_verts);
                for b in ghda[off..end].as_chunks::<8>().0 {
                    sub.normals.push([
                        f16::from_le_bytes([b[0], b[1]]).to_f32(),
                        f16::from_le_bytes([b[2], b[3]]).to_f32(),
                        f16::from_le_bytes([b[4], b[5]]).to_f32(),
                    ]);
                    sub.normal_w.push(f16::from_le_bytes([b[6], b[7]]).to_f32());
                }
            }
        }
        b"vtan" => {
            let end = off + n_verts * 4;
            if end <= ghda.len() {
                sub.tangents_raw = ghda[off..end].as_chunks::<4>().0.to_vec();
            }
        }
        b"vuvs" => {
            if has_uv1 && off + n_verts * 8 <= ghda.len() {
                sub.uv0.reserve(n_verts);
                sub.uv1.reserve(n_verts);
                for b in ghda[off..off + n_verts * 8].as_chunks::<8>().0 {
                    sub.uv0.push([
                        f32::from(LittleEndian::read_i16(&b[0..2])) / KT_UV_SCALE,
                        f32::from(LittleEndian::read_i16(&b[2..4])) / KT_UV_SCALE,
                    ]);
                    sub.uv1.push([
                        f32::from(LittleEndian::read_i16(&b[4..6])) / KT_UV_SCALE,
                        f32::from(LittleEndian::read_i16(&b[6..8])) / KT_UV_SCALE,
                    ]);
                }
            } else if off + n_verts * 4 <= ghda.len() {
                sub.uv0 = ghda[off..off + n_verts * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| {
                        [
                            f32::from(LittleEndian::read_i16(&b[0..2])) / KT_UV_SCALE,
                            f32::from(LittleEndian::read_i16(&b[2..4])) / KT_UV_SCALE,
                        ]
                    })
                    .collect();
            }
        }
        b"vski" => {
            let end = off + n_verts * 8;
            if end <= ghda.len() {
                sub.skin_weights = ghda[off..end]
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| P3dSkinWeight {
                        bone_indices: [b[0], b[1], b[2], b[3]],
                        weights: [b[4], b[5], b[6], b[7]],
                    })
                    .collect();
            }
        }
        _ => {}
    }
}

fn decode_p3d_indices(ghda: &[u8], idx_off: usize, n_verts: usize, n_indices: usize) -> Vec<u32> {
    if n_verts > 65_535 && idx_off + n_indices * 4 <= ghda.len() {
        ghda[idx_off..idx_off + n_indices * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    } else if idx_off + n_indices * 2 <= ghda.len() {
        ghda[idx_off..idx_off + n_indices * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u32::from(u16::from_le_bytes(*b)))
            .collect()
    } else {
        Vec::new()
    }
}

fn parse_p3d_nods(
    raw: &[u8],
    nods_chunk: &RiffChunk,
    parent: Option<usize>,
    depth: usize,
    parent_world: Mat4,
    out: &mut Vec<P3dNode>,
) -> Result<()> {
    let mut name = String::new();
    let mut local = Mat4::IDENTITY;
    let mut mesh_index = None;
    let mut phys_shapes = Vec::new();
    let mut child_nods = Vec::new();

    for c in &nods_chunk.children {
        match c.id_str() {
            "NoHe" => {
                let (n, m) = parse_nohe(c.payload(raw));
                name = n;
                local = m;
            }
            "MeRe" => {
                let p = c.payload(raw);
                if p.len() >= 4 {
                    mesh_index = Some(LittleEndian::read_u32(&p[0..4]));
                }
            }
            "PhAc" => {
                phys_shapes.extend(parse_phac(c.payload(raw))?);
            }
            "LIST" if c.form_str() == Some("Nods") => {
                child_nods.push(c);
            }
            _ => {}
        }
    }

    let world = parent_world * local;
    let my_idx = out.len();
    out.push(P3dNode {
        name,
        local,
        world,
        parent,
        depth,
        mesh_index,
        phys_shapes,
    });

    for child in child_nods {
        parse_p3d_nods(raw, child, Some(my_idx), depth + 1, world, out)?;
    }
    Ok(())
}

fn parse_nohe(b: &[u8]) -> (String, Mat4) {
    if b.len() < 6 {
        return (String::new(), Mat4::IDENTITY);
    }
    let nlen = LittleEndian::read_u32(&b[2..6]) as usize;
    let name = if 6 + nlen <= b.len() {
        String::from_utf8_lossy(&b[6..6 + nlen]).into_owned()
    } else {
        String::new()
    };
    let moff = 6 + nlen + 2; // u16 transform flag/version
    let mat = if moff + 64 <= b.len() {
        read_mat4(&b[moff..moff + 64])
    } else {
        Mat4::IDENTITY
    };
    (name, mat)
}

fn read_mat4(b: &[u8]) -> Mat4 {
    let mut cols = [0.0f32; 16];
    for (k, slot) in cols.iter_mut().enumerate() {
        *slot = LittleEndian::read_f32(&b[k * 4..k * 4 + 4]);
    }
    Mat4::from_cols_array(&cols)
}

fn parse_p3d_lods(b: &[u8]) -> Vec<f32> {
    if b.len() < 6 {
        return Vec::new();
    }
    let count = LittleEndian::read_u32(&b[2..6]) as usize;
    let mut dists = Vec::with_capacity(count);
    for i in 0..count {
        let off = 6 + i * 4;
        if off + 4 <= b.len() {
            dists.push(LittleEndian::read_f32(&b[off..off + 4]));
        }
    }
    dists
}

fn parse_p3d_skin(b: &[u8]) -> Vec<P3dSkinCluster> {
    if b.len() < 6 {
        return Vec::new();
    }
    let mut pos = 2usize; // u16 version
    let n_clusters = LittleEndian::read_u32(&b[pos..pos + 4]) as usize;
    pos += 4;

    let mut clusters = Vec::with_capacity(n_clusters);
    for _ in 0..n_clusters {
        if pos + 6 > b.len() {
            break;
        }
        let _cver = LittleEndian::read_u16(&b[pos..pos + 2]);
        pos += 2;
        let mlen = LittleEndian::read_u32(&b[pos..pos + 4]) as usize;
        pos += 4;
        if pos + mlen + 12 > b.len() {
            break;
        }
        let mesh_name = String::from_utf8_lossy(&b[pos..pos + mlen]).into_owned();
        pos += mlen;
        pos += 8; // 8-byte header/flags before bone count
        let n_bones = LittleEndian::read_u32(&b[pos..pos + 4]) as usize;
        pos += 4;

        let mut bones = Vec::with_capacity(n_bones);
        for _ in 0..n_bones {
            if pos + 6 > b.len() {
                break;
            }
            let _bver = LittleEndian::read_u16(&b[pos..pos + 2]);
            pos += 2;
            let blen = LittleEndian::read_u32(&b[pos..pos + 4]) as usize;
            pos += 4;
            if pos + blen + 66 > b.len() {
                break;
            }
            let bone_name = String::from_utf8_lossy(&b[pos..pos + blen]).into_owned();
            pos += blen;
            let inv_bind_matrix = read_mat4(&b[pos..pos + 64]);
            pos += 64;
            pos += 2; // 0xCDAB
            bones.push(P3dSkinBone {
                name: bone_name,
                inv_bind_matrix,
            });
        }
        if pos + 2 <= b.len() && b[pos..pos + 2] == [0xCD, 0xAB] {
            pos += 2;
        }
        clusters.push(P3dSkinCluster { mesh_name, bones });
    }
    clusters
}

fn parse_phac(b: &[u8]) -> Result<Vec<P3dPhysShape>> {
    if b.len() < 10 {
        return Ok(Vec::new());
    }
    let mut pos = 2usize; // u16 version (3)
    let _actor_flags = LittleEndian::read_u32(&b[pos..pos + 4]);
    pos += 4;
    let n_shapes = LittleEndian::read_u32(&b[pos..pos + 4]) as usize;
    pos += 4;

    let mut shapes = Vec::with_capacity(n_shapes);
    for _ in 0..n_shapes {
        if pos + 4 > b.len() {
            break;
        }
        let nlen = LittleEndian::read_u32(&b[pos..pos + 4]) as usize;
        pos += 4;
        if pos + nlen + 74 > b.len() {
            break;
        }
        let name = String::from_utf8_lossy(&b[pos..pos + nlen]).into_owned();
        pos += nlen;

        let shape_type = LittleEndian::read_u32(&b[pos..pos + 4]);
        pos += 4;
        let local_matrix = read_mat4(&b[pos..pos + 64]);
        pos += 64;
        let skin_width = LittleEndian::read_f32(&b[pos..pos + 4]);
        pos += 4;
        let _shape_ver = LittleEndian::read_u16(&b[pos..pos + 2]);
        pos += 2;

        let kind = parse_phac_shape_kind(b, &mut pos, &name, shape_type)?;
        let is_unknown = matches!(kind, P3dPhysShapeKind::Unknown { .. });
        if !is_unknown && pos + 2 <= b.len() && b[pos..pos + 2] == [0xCD, 0xAB] {
            pos += 2;
        }
        shapes.push(P3dPhysShape {
            name,
            local_matrix,
            skin_width,
            kind,
        });
        if is_unknown {
            break;
        }
    }
    Ok(shapes)
}

fn parse_phac_shape_kind(
    b: &[u8],
    pos: &mut usize,
    name: &str,
    shape_type: u32,
) -> Result<P3dPhysShapeKind> {
    let kind = match shape_type {
        1 => {
            // KT Engine PhAc Box stores FULL extents [dx, dy, dz]; convert to half-extents.
            if *pos + 12 > b.len() {
                bail!("Truncated P3D PhAc Box shape '{name}'");
            }
            let half_extents = [
                LittleEndian::read_f32(&b[*pos..*pos + 4]) * 0.5,
                LittleEndian::read_f32(&b[*pos + 4..*pos + 8]) * 0.5,
                LittleEndian::read_f32(&b[*pos + 8..*pos + 12]) * 0.5,
            ];
            *pos += 12;
            P3dPhysShapeKind::Box { half_extents }
        }
        6 => {
            // KT Engine PhAc Capsule stores FULL total height and radius; convert to PhysX/UE
            // cylindrical half-height (`total_height = 2 * (half_height + radius)`).
            if *pos + 8 > b.len() {
                bail!("Truncated P3D PhAc Capsule shape '{name}'");
            }
            let full_height = LittleEndian::read_f32(&b[*pos..*pos + 4]).abs();
            let radius = LittleEndian::read_f32(&b[*pos + 4..*pos + 8]).abs();
            let half_height = (full_height * 0.5 - radius).max(0.01);
            *pos += 8;
            P3dPhysShapeKind::Capsule {
                half_height,
                radius,
            }
        }
        4 => {
            // Convex hull: hash u32, count u32, nxs_len u32, NXS\x01CVXM...
            if *pos + 12 > b.len() {
                bail!("Truncated P3D PhAc Convex header '{name}'");
            }
            let _hash = LittleEndian::read_u32(&b[*pos..*pos + 4]);
            let _count = LittleEndian::read_u32(&b[*pos + 4..*pos + 8]);
            let nxs_len = LittleEndian::read_u32(&b[*pos + 8..*pos + 12]) as usize;
            *pos += 12;
            if *pos + nxs_len > b.len() {
                bail!("Truncated P3D PhAc Convex NXS payload '{name}'");
            }
            let vertices = parse_physx_nxs_convex(&b[*pos..*pos + nxs_len])?;
            *pos += nxs_len;
            P3dPhysShapeKind::Convex { vertices }
        }
        5 => {
            // TriangleMesh: hash u32, count u32, nxs_len u32, NXS\x01MESH...
            if *pos + 12 > b.len() {
                bail!("Truncated P3D PhAc Mesh header '{name}'");
            }
            let _hash = LittleEndian::read_u32(&b[*pos..*pos + 4]);
            let _count = LittleEndian::read_u32(&b[*pos + 4..*pos + 8]);
            let nxs_len = LittleEndian::read_u32(&b[*pos + 8..*pos + 12]) as usize;
            *pos += 12;
            if *pos + nxs_len > b.len() {
                bail!("Truncated P3D PhAc Mesh NXS payload '{name}'");
            }
            let (positions, triangles, tri_materials) =
                parse_physx_nxs_mesh(&b[*pos..*pos + nxs_len])?;
            *pos += nxs_len;
            P3dPhysShapeKind::TriangleMesh {
                positions,
                triangles,
                tri_materials,
            }
        }
        other => P3dPhysShapeKind::Unknown { shape_type: other },
    };
    Ok(kind)
}

/// Extract hull vertices from a `PhysX` 3.x cooked `NXS\x01CVXM` convex mesh buffer.
pub fn parse_physx_nxs_convex(cb: &[u8]) -> Result<Vec<[f32; 3]>> {
    if cb.len() < 40 || &cb[0..8] != b"NXS\x01CVXM" {
        bail!("Invalid PhysX NXS CVXM header");
    }
    // Locate `ICE\x01CVHL` convex hull sub-header inside the cooked buffer
    let cvhl = cb
        .windows(8)
        .position(|w| w == b"ICE\x01CVHL")
        .ok_or_else(|| anyhow::anyhow!("Missing ICE\\x01CVHL in PhysX convex mesh"))?;
    let hdr = cvhl + 8;
    if hdr + 20 > cb.len() {
        bail!("Truncated ICE CVHL header");
    }
    let _ver = LittleEndian::read_u32(&cb[hdr..hdr + 4]);
    let n_verts = LittleEndian::read_u32(&cb[hdr + 4..hdr + 8]) as usize;
    let v_start = hdr + 20; // skips ver, n_verts, n_edges, n_polys, n_indices
    let v_end = v_start + n_verts * 12;
    if v_end > cb.len() {
        bail!("Truncated ICE CVHL vertices");
    }
    Ok(cb[v_start..v_end]
        .as_chunks::<12>()
        .0
        .iter()
        .map(|b| {
            [
                LittleEndian::read_f32(&b[0..4]),
                LittleEndian::read_f32(&b[4..8]),
                LittleEndian::read_f32(&b[8..12]),
            ]
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};

    fn wrcg_win32_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("work")
            .join("wrcg_fs")
            .join("WIN32")
    }

    fn graph_root() -> PathBuf {
        wrcg_win32_root().join("GRAPH")
    }

    fn collect_files(root: &Path, ext: &str) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(dir).unwrap() {
                let p = entry.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else if p
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case(ext))
                {
                    out.push(p);
                }
            }
        }
        out.sort();
        out
    }

    #[test]
    fn p3d_psi_pma_parse_all_cached_graph_assets() {
        let root = graph_root();
        if !root.is_dir() {
            eprintln!(
                "Skipping P3D/PSI/PMA scan test (missing {})",
                root.display()
            );
            return;
        }

        let psis = collect_files(&root, "PSI");
        assert!(psis.len() >= 50);
        for p in &psis {
            let psi = read_psi(&fs::read(p).unwrap())
                .unwrap_or_else(|e| panic!("PSI failed {}: {e}", p.display()));
            assert!(!psi.p3d_path.is_empty(), "{}: empty p3d_path", p.display());
        }

        let pmas = collect_files(&root, "PMA");
        assert_eq!(pmas.len(), 120);
        for p in &pmas {
            let pma = read_pma(&fs::read(p).unwrap())
                .unwrap_or_else(|e| panic!("PMA failed {}: {e}", p.display()));
            assert!(!pma.name.is_empty(), "{}: empty pma name", p.display());
            assert!(!pma.effect.is_empty(), "{}: empty pma effect", p.display());
        }

        let p3ds = collect_files(&root, "P3D");
        assert_eq!(p3ds.len(), 69);
        let mut total_phys_shapes = 0usize;
        let mut total_skinned_models = 0usize;
        for p in &p3ds {
            let model = read_p3d(&fs::read(p).unwrap())
                .unwrap_or_else(|e| panic!("P3D failed {}: {e}", p.display()));
            assert!(!model.nodes.is_empty(), "{}: empty nodes", p.display());
            if !model.skins.is_empty() {
                total_skinned_models += 1;
            }
            for n in &model.nodes {
                total_phys_shapes += n.phys_shapes.len();
            }
        }
        assert!(total_phys_shapes >= 20);
        assert!(total_skinned_models >= 1);
    }

    #[test]
    fn p3d_oracle_balloon_skin_and_physx_shapes() {
        let root = graph_root();
        if !root.is_dir() {
            return;
        }

        // 1. Advertising balloon PSI + P3D + PMA
        let mkt = root
            .join("COUNTRY_PROPS")
            .join("DE_DEUTSCHLAND")
            .join("MARKETING");
        let psi = read_psi(&fs::read(mkt.join("ADVERTISINGBALLOON.PSI")).unwrap()).unwrap();
        assert!(psi.p3d_path.ends_with("ADVERTISINGBALLOON.P3D"));
        assert_eq!(psi.material_bindings.len(), 2);
        assert!(psi.material_bindings["Balloon"].ends_with("BALLOON_MATERIAL.PMA"));

        let pma =
            read_pma(&fs::read(mkt.join("PMA").join("BALLOON_MATERIAL.PMA")).unwrap()).unwrap();
        assert_eq!(pma.name, "BALLOON_MATERIAL");
        assert!(
            pma.diffuse_map()
                .unwrap()
                .ends_with("ADVERTISINGBALLOON_ADAC_DIFF.PTX")
        );
        assert!(
            pma.normal_map()
                .unwrap()
                .ends_with("ADVERTISINGBALLOON_NRM.PTX")
        );
        assert!(
            pma.structure_map()
                .unwrap()
                .ends_with("ADVERTISINGBALLOON_IOR.PTX")
        );

        let balloon =
            read_p3d(&fs::read(mkt.join("MESH").join("ADVERTISINGBALLOON.P3D")).unwrap()).unwrap();
        assert_eq!(balloon.meshes.len(), 2);
        assert_eq!(balloon.meshes[0].submeshes[0].positions.len(), 659);
        assert_eq!(balloon.meshes[0].submeshes[0].indices.len(), 999 * 3);
        assert_eq!(balloon.lod_distances, vec![60.0, 75.0]);

        // 2. Skinned prop (FLAG_01_METAL.P3D) -> Skin bones + GHda vski weights
        let all_p3ds = collect_files(&root, "P3D");
        let find_p3d = |name: &str| {
            all_p3ds
                .iter()
                .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(name))
                .cloned()
                .unwrap_or_else(|| panic!("Missing {name}"))
        };

        let flag = read_p3d(&fs::read(find_p3d("FLAG_01_METAL.P3D")).unwrap()).unwrap();
        assert!(!flag.skins.is_empty());
        assert_eq!(flag.skins[0].bones.len(), 13);
        assert_eq!(flag.meshes[0].submeshes[0].skin_weights.len(), 60);

        // 3. PhysX shapes: Box (half-extents), Convex, TriangleMesh, Capsule (cylindrical half-height)
        let bldg = read_p3d(&fs::read(find_p3d("BUILDING_01_PANZERPLATTE.P3D")).unwrap()).unwrap();
        assert!(
            bldg.nodes
                .iter()
                .flat_map(|n| &n.phys_shapes)
                .any(|s| matches!(
                    s.kind,
                    P3dPhysShapeKind::Box { half_extents }
                        if (half_extents[0] - 2.006).abs() < 0.05
                            && (half_extents[1] - 9.08).abs() < 0.05
                            && (half_extents[2] - 2.515).abs() < 0.05
                ))
        );

        let plot = read_p3d(&fs::read(find_p3d("PLOT02_CHECKPOINT.P3D")).unwrap()).unwrap();
        assert!(
            plot.nodes
                .iter()
                .flat_map(|n| &n.phys_shapes)
                .any(|s| matches!(
                    &s.kind,
                    P3dPhysShapeKind::Convex { vertices } if vertices.len() == 8
                ))
        );

        let tower = read_p3d(&fs::read(find_p3d("TOWER_PANZERPLATTE.P3D")).unwrap()).unwrap();
        assert!(
            tower
                .nodes
                .iter()
                .flat_map(|n| &n.phys_shapes)
                .any(|s| matches!(
                    &s.kind,
                    P3dPhysShapeKind::TriangleMesh { positions, triangles, .. }
                        if positions.len() == 32 && triangles.len() == 60
                ))
        );

        let ext = read_p3d(&fs::read(find_p3d("EXTINGUISHER.P3D")).unwrap()).unwrap();
        assert!(
            ext.nodes
                .iter()
                .flat_map(|n| &n.phys_shapes)
                .any(|s| matches!(
                    s.kind,
                    P3dPhysShapeKind::Capsule { half_height, radius }
                        if (half_height - 0.266).abs() < 0.02
                            && (radius - 0.209).abs() < 0.02
                            && (2.0 * (half_height + radius) - 0.95).abs() < 0.02
                ))
        );
    }

    #[test]
    fn p3d_phac_box_and_capsule_half_extents() {
        // Synthetic PhAc buffer containing 1 Box (raw full extents [8.0, 20.0, 10.0]) and
        // 1 Capsule (raw full height 0.95, radius 0.209).
        let mut buf = Vec::new();
        buf.extend_from_slice(&3u16.to_le_bytes()); // version = 3
        buf.extend_from_slice(&0u32.to_le_bytes()); // actor_flags
        buf.extend_from_slice(&2u32.to_le_bytes()); // n_shapes = 2

        let push_shape_header = |out: &mut Vec<u8>, name: &str, shape_type: u32| {
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&shape_type.to_le_bytes());
            for col in Mat4::IDENTITY.to_cols_array() {
                out.extend_from_slice(&col.to_le_bytes());
            }
            out.extend_from_slice(&0.02f32.to_le_bytes()); // skin_width
            out.extend_from_slice(&1u16.to_le_bytes()); // shape_ver
        };

        push_shape_header(&mut buf, "TestBox", 1);
        for v in [8.0f32, 20.0, 10.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&[0xCD, 0xAB]);

        push_shape_header(&mut buf, "TestCapsule", 6);
        for v in [0.95f32, 0.209] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&[0xCD, 0xAB]);

        let shapes = parse_phac(&buf).expect("parse synthetic PhAc");
        assert_eq!(shapes.len(), 2);
        match shapes[0].kind {
            P3dPhysShapeKind::Box { half_extents } => {
                assert!((half_extents[0] - 4.0).abs() < 1e-6);
                assert!((half_extents[1] - 10.0).abs() < 1e-6);
                assert!((half_extents[2] - 5.0).abs() < 1e-6);
            }
            ref other => panic!("Expected Box shape, got {other:?}"),
        }
        match shapes[1].kind {
            P3dPhysShapeKind::Capsule {
                half_height,
                radius,
            } => {
                assert!((radius - 0.209).abs() < 1e-6);
                assert!((half_height - (0.95 * 0.5 - 0.209)).abs() < 1e-6);
                assert!((2.0 * (half_height + radius) - 0.95).abs() < 1e-5);
            }
            ref other => panic!("Expected Capsule shape, got {other:?}"),
        }

        // Real cached oracle: BATIMENT_DASAUTO.P3D & TABLE_2.P3D Box half_extents must equal
        // half of the mesh full bounding box (never 2x full extents).
        let root = graph_root();
        if !root.is_dir() {
            return;
        }
        let all_p3ds = collect_files(&root, "P3D");
        for target in ["BATIMENT_DASAUTO.P3D", "TABLE_2.P3D"] {
            let Some(path) = all_p3ds
                .iter()
                .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(target))
            else {
                continue;
            };
            let model = read_p3d(&fs::read(path).unwrap()).unwrap();
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            for m in &model.meshes {
                if m.bbox_min.is_finite() && m.bbox_max.is_finite() {
                    bmin = bmin.min(m.bbox_min);
                    bmax = bmax.max(m.bbox_max);
                }
            }
            let mut mesh_half = ((bmax - bmin) * 0.5).to_array();
            mesh_half.sort_by(f32::total_cmp);

            let box_shape = model
                .nodes
                .iter()
                .flat_map(|n| &n.phys_shapes)
                .find_map(|s| match s.kind {
                    P3dPhysShapeKind::Box { half_extents } => Some(half_extents),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{target}: expected PhAc Box shape"));
            let mut phys_half = box_shape;
            phys_half.sort_by(f32::total_cmp);
            for axis in 0..3 {
                assert!(
                    (phys_half[axis] - mesh_half[axis]).abs() < 0.15,
                    "{target} axis {axis}: PhAc half_extents={phys_half:?} vs mesh half_bbox={mesh_half:?}"
                );
            }
        }
    }

    #[test]
    fn pma_semantic_pbr_classification_across_cached_graph_assets() {
        let root = graph_root();
        if !root.is_dir() {
            eprintln!(
                "Skipping PMA semantic classification test (missing {})",
                root.display()
            );
            return;
        }

        let pmas = collect_files(&root, "PMA");
        assert_eq!(pmas.len(), 120);

        let mut counts = BTreeMap::<WrcgMaterialClass, usize>::new();
        for p in &pmas {
            let pma = read_pma(&fs::read(p).unwrap()).unwrap();
            let meta = pma.pbr_metadata();
            *counts.entry(meta.class).or_default() += 1;
            if meta.class == WrcgMaterialClass::PropMaskedTwoSided {
                assert!(
                    meta.two_sided,
                    "{}: PropMaskedTwoSided must be two-sided",
                    p.display()
                );
            }
        }

        assert_eq!(counts.get(&WrcgMaterialClass::Decal).copied(), Some(40));
        assert_eq!(counts.get(&WrcgMaterialClass::Glass).copied(), Some(1));
        assert_eq!(counts.get(&WrcgMaterialClass::Emissive).copied(), Some(3));
        assert_eq!(
            counts.get(&WrcgMaterialClass::PropMaskedTwoSided).copied(),
            Some(3)
        );
        assert_eq!(
            counts.get(&WrcgMaterialClass::PropOpaque).copied(),
            Some(73)
        );

        // Verify concrete cached assets and typed accessors:
        let find_pma = |name: &str| {
            let p = pmas
                .iter()
                .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(name))
                .unwrap_or_else(|| panic!("Missing {name}"));
            read_pma(&fs::read(p).unwrap()).unwrap()
        };

        let glass_pma = find_pma("GLASS.PMA");
        let glass = glass_pma.pbr_metadata();
        assert_eq!(glass.class, WrcgMaterialClass::Glass);
        assert!(
            glass.tint_rgba[3] < 0.5,
            "GLASS.PMA expected translucent alpha"
        );

        let light_pma = find_pma("CONSTRUCTION_LIGHT_01.PMA");
        let light = light_pma.pbr_metadata();
        assert_eq!(light.class, WrcgMaterialClass::Emissive);
        assert!(light.emissive_map.unwrap().ends_with("_EMI.PTX"));
        assert!(light.diffuse_map.unwrap().ends_with("_DIFF.PTX"));
        assert!(light.normal_map.unwrap().ends_with("_NRM.PTX"));
        assert!(light.ior_map.unwrap().ends_with("_IOR.PTX"));

        let screen_pma = find_pma("GIANT_SCREEN_01_EU.PMA");
        let screen = screen_pma.pbr_metadata();
        assert_eq!(screen.class, WrcgMaterialClass::Emissive);

        let haystack_pma = find_pma("HAYSTACK_ADAC.PMA");
        let haystack = haystack_pma.pbr_metadata();
        assert_eq!(haystack.class, WrcgMaterialClass::PropMaskedTwoSided);
        assert!(haystack.alpha_tested);
        assert!(haystack.two_sided);

        let tape_pma = find_pma("TAPE_STRIPED.PMA");
        let tape = tape_pma.pbr_metadata();
        assert_eq!(tape.class, WrcgMaterialClass::PropOpaque);
        assert!((tape.uv_tiling[0] - 1.0).abs() < 1e-4);
        assert!((tape.uv_tiling[1] - 0.12).abs() < 1e-2);
        assert!((tape.uv_tiling[2] - 1.0).abs() < 1e-4);
        assert!((tape.uv_tiling[3] - 0.15).abs() < 1e-2);

        let decal_pma = find_pma("CONCRET_DECAL_PANZERCC_02.PMA");
        let decal = decal_pma.pbr_metadata();
        assert_eq!(decal.class, WrcgMaterialClass::Decal);
        assert!(decal.alpha_tested);

        // Verify engine water / terrain / road materials when cached
        let eng = wrcg_win32_root().join("ENGINE").join("MATERIALS");
        if eng.is_dir() {
            let lake = read_pma(&fs::read(eng.join("LAKEMATERIAL.PMA")).unwrap()).unwrap();
            assert_eq!(lake.material_class(), WrcgMaterialClass::Water);

            let terrain = read_pma(&fs::read(eng.join("TERRAINMATERIAL.PMA")).unwrap()).unwrap();
            assert_eq!(terrain.material_class(), WrcgMaterialClass::Terrain);

            let road = read_pma(&fs::read(eng.join("PROCEDURALROAD.PMA")).unwrap()).unwrap();
            assert_eq!(road.material_class(), WrcgMaterialClass::RoadAsphalt);
            assert_eq!(
                road.uv_tiling(),
                [1.0, 1.0, 0.0, 0.0],
                "world-space Tiling on PROCEDURALROAD.PMA must not leak into UV0 uv_tiling"
            );
        }
    }

    #[test]
    fn pma_uv_tiling_ignores_world_space_tiling_and_reads_tile_uv() {
        let mk = |key: &str, val: PmaParam| PmaMaterial {
            version: 7,
            name: "MAT".to_string(),
            effect: "DATA:/ENGINE/EFFECTS/SURFACES/PBR/GENERIC.PFX".to_string(),
            has_blend: false,
            blend_bytes: [0; 5],
            switches: BTreeMap::new(),
            params: BTreeMap::from([(key.to_string(), val)]),
        };
        assert_eq!(
            mk("Tiling", PmaParam::Float(0.07)).uv_tiling(),
            [1.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            mk("TileUV", PmaParam::Vec4([0.155, 1.0, 0.155, 0.0])).uv_tiling(),
            [0.155, 1.0, 0.155, 0.0]
        );
    }

    #[test]
    fn pma_semantic_foliage_classification() {
        let mut params = BTreeMap::new();
        params.insert(
            "DiffuseMap".to_string(),
            PmaParam::Texture("DATA:/GRAPH/VEGETATION/PINE_LEAF_DIFF.PTX".to_string()),
        );
        let foliage = PmaMaterial {
            version: 7,
            name: "PINE_LEAVES".to_string(),
            effect: "DATA:/ENGINE/EFFECTS/SURFACES/PBR/SPEEDTREE.PFX".to_string(),
            has_blend: false,
            blend_bytes: [0; 5],
            switches: BTreeMap::from([("Use AlphaTest".to_string(), 1)]),
            params,
        };
        let meta = foliage.pbr_metadata();
        assert_eq!(meta.class, WrcgMaterialClass::Foliage);
        assert!(meta.alpha_tested);
        assert!(meta.two_sided);
    }

    #[test]
    fn mirrored_subnode_normals_match_flipped_triangle_cross_product() {
        // Two triangles on the +X and +Z faces of a unit box with outward RH CCW normals.
        let mesh = P3dMesh {
            name: "MirroredBox".into(),
            bbox_min: Vec3::ZERO,
            bbox_max: Vec3::ONE,
            submeshes: vec![P3dSubmesh {
                formats: vec!["POS_".into(), "NORM".into()],
                positions: vec![
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [1.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [0.0, 1.0, 1.0],
                ],
                normals: vec![
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0],
                ],
                normal_w: Vec::new(),
                tangents_raw: Vec::new(),
                uv0: Vec::new(),
                uv1: Vec::new(),
                skin_weights: Vec::new(),
                indices: vec![0, 1, 2, 3, 4, 5],
            }],
        };
        let node = P3dNode {
            name: "MirrorNode".into(),
            parent: None,
            depth: 0,
            local: Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)),
            world: Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)),
            mesh_index: Some(0),
            phys_shapes: Vec::new(),
        };
        let mut out = Vec::new();
        append_transformed_mesh_sections(&node, &mesh, None, &mut out);
        assert_eq!(out.len(), 1);
        let sec = &out[0];
        assert_eq!(sec.indices, vec![0, 2, 1, 3, 5, 4]);
        for tri in sec.indices.as_chunks::<3>().0 {
            let a = Vec3::from_array(sec.positions[tri[0] as usize]);
            let b = Vec3::from_array(sec.positions[tri[1] as usize]);
            let c = Vec3::from_array(sec.positions[tri[2] as usize]);
            let face_n = (b - a).cross(c - a).normalize();
            for &vi in tri {
                let vn = Vec3::from_array(sec.normals[vi as usize]);
                assert!(
                    vn.dot(face_n) > 0.999,
                    "mirrored vertex normal {vn:?} inverted vs flipped face normal {face_n:?}"
                );
            }
        }
        // Reflected +X face must point -X; reflected +Z face must remain +Z.
        assert!((Vec3::from_array(sec.normals[0]) - Vec3::NEG_X).length() < 1e-5);
        assert!((Vec3::from_array(sec.normals[3]) - Vec3::Z).length() < 1e-5);
    }

    #[test]
    fn p3d_extract_lod0_render_sections_matches_panzerplatte_props() {
        let win32 = wrcg_win32_root();
        if !win32.join("GRAPH").is_dir() {
            eprintln!("Skipping P3D LOD0 extraction test (missing cached GRAPH)");
            return;
        }

        let load = |rel_psi: &str| -> Vec<P3dRenderSection> {
            let psi = read_psi(&fs::read(win32.join(rel_psi)).unwrap()).unwrap();
            let p3d_rel = resolve_data_uri(&psi.p3d_path);
            let p3d_fs = win32.parent().unwrap().join(p3d_rel);
            let model = read_p3d(&fs::read(&p3d_fs).unwrap()).unwrap();
            model.extract_lod0_render_sections(&psi.material_bindings)
        };

        // 1. Multi-LOD building: only LOD0 (`Building_01_Panzerplatte`, 3,392 tris), not LOD1/2/3
        let bldg = load("GRAPH/COUNTRY_PROPS/SSS_DE_PANZERPLATTE/BUILDING_01_PANZERPLATTE.PSI");
        assert_eq!(bldg.len(), 1);
        assert_eq!(bldg[0].node_name, "Building_01_Panzerplatte");
        assert_eq!(bldg[0].indices.len() / 3, 3392);
        assert_eq!(bldg[0].positions.len(), bldg[0].normals.len());
        assert_eq!(bldg[0].positions.len(), bldg[0].uv0.len());
        assert!(
            bldg[0]
                .pma_path
                .as_deref()
                .is_some_and(|p| p.ends_with("TOWER_BUILDING_01_PANZERPLATTE.PMA"))
        );

        // 2. Start arch: only LOD0 (`Marketing_Ark`, 2,644 tris)
        let arch = load("GRAPH/MARKETING/ARCH_MARKETING/ARK_YELLOW.PSI");
        assert_eq!(arch.len(), 1);
        assert_eq!(arch[0].node_name, "Marketing_Ark");
        assert_eq!(arch[0].indices.len() / 3, 2644);
        assert!(
            arch[0]
                .pma_path
                .as_deref()
                .is_some_and(|p| p.ends_with("ARK_YELLOW.PMA"))
        );

        // 3. Breakable roadside banner: keeps intact `Roadside_Banner_OK` (1,496 tris), drops `_Break` & `_LOD1/2`
        let banner = load("GRAPH/MARKETING/ROADSIDE_BANNER/CMN_BANNER_PIRELLI.PSI");
        assert_eq!(banner.len(), 1);
        assert_eq!(banner[0].node_name, "Roadside_Banner_OK");
        assert_eq!(banner[0].indices.len() / 3, 1496);
        assert!(
            banner[0]
                .pma_path
                .as_deref()
                .is_some_and(|p| p.ends_with("CMN_BANNER_PIRELLI.PMA"))
        );

        // 4. Multi-slot national flags & multi-LOD building extraction
        verify_multi_slot_flags_and_building_lods(&win32);

        // 5. Flag: single LOD0 mesh with PMA binding
        let flag = load("GRAPH/MARKETING/FLAGS/DRAPEAU_03.PSI");
        assert_eq!(flag.len(), 1);
        assert_eq!(flag[0].node_name, "DRAPEAU_MARKETING");
        assert!(flag[0].indices.len() >= 300);
        assert!(
            flag[0]
                .pma_path
                .as_deref()
                .is_some_and(|p| p.ends_with("DRAPEAU_03.PMA"))
        );
    }

    fn verify_multi_slot_flags_and_building_lods(win32: &Path) {
        let load_lod = |rel_psi: &str, lod: u8| -> Vec<P3dRenderSection> {
            let psi = read_psi(&fs::read(win32.join(rel_psi)).unwrap()).unwrap();
            let p3d_rel = resolve_data_uri(&psi.p3d_path);
            let p3d_fs = win32.parent().unwrap().join(p3d_rel);
            let model = read_p3d(&fs::read(&p3d_fs).unwrap()).unwrap();
            model.extract_lod_render_sections(lod, &psi.material_bindings_by_slot)
        };
        let flag_be = load_lod("GRAPH/PROPS/FLAGS/FLAGS/FLAG_01_METAL_BE.PSI", 0);
        assert_eq!(
            flag_be.len(),
            2,
            "FLAG_01_METAL_BE should have 2 submesh sections (flag cloth + metal pole)"
        );
        assert!(
            flag_be[0]
                .pma_path
                .as_deref()
                .is_some_and(|p| p.ends_with("FLAG_01_BE.PMA")),
            "Expected slot 0 to bind FLAG_01_BE.PMA, got {:?}",
            flag_be[0].pma_path
        );
        assert!(
            flag_be[1]
                .pma_path
                .as_deref()
                .is_some_and(|p| p.ends_with("FLAG_01.PMA")),
            "Expected slot 1 to bind FLAG_01.PMA, got {:?}",
            flag_be[1].pma_path
        );
        let flag_uk = load_lod("GRAPH/PROPS/FLAGS/FLAGS/FLAG_01_METAL_UK.PSI", 0);
        assert_eq!(flag_uk.len(), 2);
        assert!(
            flag_uk[0]
                .pma_path
                .as_deref()
                .is_some_and(|p| p.ends_with("FLAG_01_UK.PMA"))
        );

        let bldg_lod1 = load_lod(
            "GRAPH/COUNTRY_PROPS/SSS_DE_PANZERPLATTE/BUILDING_01_PANZERPLATTE.PSI",
            1,
        );
        let bldg_lod2 = load_lod(
            "GRAPH/COUNTRY_PROPS/SSS_DE_PANZERPLATTE/BUILDING_01_PANZERPLATTE.PSI",
            2,
        );
        assert_eq!(bldg_lod1.len(), 1);
        assert_eq!(bldg_lod1[0].indices.len() / 3, 2720);
        assert_eq!(bldg_lod2.len(), 1);
        assert_eq!(bldg_lod2[0].indices.len() / 3, 969);
    }

    #[test]
    fn multi_ghda_exotic_flora_trees_decode_all_lods_and_submeshes() {
        let install_root = PathBuf::from(
            r"D:\SteamLibrary\steamapps\common\WRC Generations - The FIA WRC Official Game",
        );
        if !install_root.join("WIN32").join("PKG").is_dir() {
            eprintln!("Skipping exotic flora multi-GHda P3D test (WRCG install not found)");
            return;
        }
        let fs = crate::gamefs::WrcgFs::new(
            install_root,
            PathBuf::from("__nonexistent_cache_for_flora_p3d_test__"),
        );
        let pkgs = fs.open_pkg_collection().expect("open WRCG PKG collection");

        // Multi-chunk GHda (> 1 MiB) Houdini trees must decode BOTH leaves (slot 0, alpha-tested)
        // and bark (slot 1, non-alpha) across LOD0..LOD2 plus the 2-tri LOD3 billboard.
        for (psi_path, min_lod0_tris) in [
            (
                "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/BAOBAB/BAOBAB.PSI",
                10_000usize,
            ),
            (
                "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/ACACIA/ACACIA.PSI",
                10_000usize,
            ),
            (
                "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/MESQUITE/MESQUITE_01.PSI",
                8_000usize,
            ),
            (
                "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/PALMTREE/PALMTREE_BIGLONG.PSI",
                6_000usize,
            ),
            (
                "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/CHERRY/CHERRY.PSI",
                9_000usize,
            ),
        ] {
            let psi = read_psi(&fs.read_bytes_with_pkg(psi_path, Some(&pkgs)).unwrap()).unwrap();
            let p3d_path = resolve_data_uri(&psi.p3d_path).to_ascii_uppercase();
            let model = read_p3d(&fs.read_bytes_with_pkg(&p3d_path, Some(&pkgs)).unwrap()).unwrap();
            let lod0 = model.extract_lod_render_sections(0, &psi.material_bindings_by_slot);
            assert_eq!(lod0.len(), 2, "{psi_path}: expected leaves + bark at LOD0");
            let lod0_tris: usize = lod0.iter().map(|s| s.indices.len() / 3).sum();
            assert!(
                lod0_tris >= min_lod0_tris,
                "{psi_path}: expected >= {min_lod0_tris} LOD0 tris, got {lod0_tris}"
            );
            assert!(
                lod0[0]
                    .pma_path
                    .as_deref()
                    .is_some_and(|p| p.ends_with("_LEAVES.PMA")),
                "{psi_path}: slot 0 should bind _LEAVES.PMA, got {:?}",
                lod0[0].pma_path
            );
            assert!(
                lod0[1]
                    .pma_path
                    .as_deref()
                    .is_some_and(|p| p.ends_with("_BARK.PMA")),
                "{psi_path}: slot 1 should bind _BARK.PMA, got {:?}",
                lod0[1].pma_path
            );
            let lod1 = model.extract_lod_render_sections(1, &psi.material_bindings_by_slot);
            let lod2 = model.extract_lod_render_sections(2, &psi.material_bindings_by_slot);
            let lod3 = model.extract_lod_render_sections(3, &psi.material_bindings_by_slot);
            assert_eq!(lod1.len(), 2, "{psi_path}: expected 2 sections at LOD1");
            assert_eq!(lod2.len(), 2, "{psi_path}: expected 2 sections at LOD2");
            assert_eq!(lod3.len(), 1, "{psi_path}: expected billboard at LOD3");
            assert_eq!(lod3[0].indices.len() / 3, 2);
        }

        // Single-material cacti also extract cleanly with bound PMAs.
        for (psi_path, expected_tris) in [
            (
                "WIN32/GRAPH/VEGETATIONS/PLANTS/CACTUS/CACTUS_MX_01_01.PSI",
                1100usize,
            ),
            (
                "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/CACTUSPRICKY/CACTUSPRICKY.PSI",
                738usize,
            ),
        ] {
            let psi = read_psi(&fs.read_bytes_with_pkg(psi_path, Some(&pkgs)).unwrap()).unwrap();
            let p3d_path = resolve_data_uri(&psi.p3d_path).to_ascii_uppercase();
            let model = read_p3d(&fs.read_bytes_with_pkg(&p3d_path, Some(&pkgs)).unwrap()).unwrap();
            let lod0 = model.extract_lod_render_sections(0, &psi.material_bindings_by_slot);
            assert_eq!(lod0.len(), 1, "{psi_path}");
            assert_eq!(lod0[0].indices.len() / 3, expected_tris, "{psi_path}");
            assert!(lod0[0].pma_path.is_some(), "{psi_path}");
        }
    }

    #[test]
    fn physics_or_col_filter_keeps_column_antenna_and_strips_col_nodes() {
        assert!(!is_physics_or_col_node_name("HR_COLUMN_ANTENNA"));
        assert!(!is_physics_or_col_node_name("Col_Statue_Base"));
        assert!(is_physics_or_col_node_name("FOO_COL"));
        assert!(is_physics_or_col_node_name("FOO_COL_01"));
        assert!(is_physics_or_col_node_name("foo_col_mesh"));
        assert!(is_physics_or_col_node_name("FOO$COL"));
        assert!(is_physics_or_col_node_name("FOO$PHYS"));
        assert!(is_physics_or_col_node_name("FOO_COLLISION"));
    }
}
