use anyhow::{Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use glam::Mat4;
use half::f16;
use std::collections::BTreeMap;

use crate::material::{MaterialClassificationInput, classify_material};
pub use crate::material::{WrcgMaterialClass, WrcgPbrMetadata};
use crate::riff::{RiffChunk, parse_riff_container, trim_rmat_zero_padding};

/// Scale factor converting KT Engine `.PRM` / `.P3D` `i16` UVs to normalized `[0, 1]` UV coordinates.
pub const KT_UV_SCALE: f32 = 4096.0;

/// Decoded `PhysX` 3.x triangle mesh: `(positions, triangles, per_triangle_material_ids)`.
pub type PhysxTriMesh = (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<u16>);

#[derive(Debug, Clone)]
pub enum PrmMatValue {
    U32(u32),
    F32(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Str(String),
}

/// Material descriptor from a `.PRM` `RMat` chunk.
#[derive(Debug, Clone)]
pub struct PrmMaterial {
    pub shader: String,
    pub flags: u8,
    pub properties: BTreeMap<String, PrmMatValue>,
}

impl PrmMaterial {
    /// Look up a non-empty string property (such as a `.PTX` texture URI).
    #[must_use]
    pub fn str_prop(&self, key: &str) -> Option<&str> {
        match self.properties.get(key) {
            Some(PrmMatValue::Str(s)) if !s.is_empty() => Some(s.as_str()),
            _ => None,
        }
    }

    /// Look up a `u32` integer/switch property.
    #[must_use]
    pub fn u32_prop(&self, key: &str) -> Option<u32> {
        match self.properties.get(key) {
            Some(PrmMatValue::U32(v)) => Some(*v),
            _ => None,
        }
    }

    /// Look up a scalar `f32` property.
    #[must_use]
    pub fn f32_prop(&self, key: &str) -> Option<f32> {
        match self.properties.get(key) {
            Some(PrmMatValue::F32(v)) => Some(*v),
            _ => None,
        }
    }

    /// Look up a `Vec4` (or `Vec3` padded with `1.0` alpha) property.
    #[must_use]
    pub fn vec4_prop(&self, key: &str) -> Option<[f32; 4]> {
        match self.properties.get(key) {
            Some(PrmMatValue::Vec4(v)) => Some(*v),
            Some(PrmMatValue::Vec3([r, g, b])) => Some([*r, *g, *b, 1.0]),
            _ => None,
        }
    }

    /// Primary diffuse/albedo texture (`_DIFF`), checking standard and procedural-road keys.
    #[must_use]
    pub fn diffuse_map(&self) -> Option<&str> {
        self.str_prop("DiffuseMap")
            .or_else(|| self.str_prop("MaterialWorldMap"))
            .or_else(|| self.str_prop("MaterialMap1"))
            .or_else(|| self.str_prop("MaterialMap2"))
    }

    /// Primary tangent-space normal texture (`_NRM`).
    #[must_use]
    pub fn normal_map(&self) -> Option<&str> {
        self.str_prop("NormalMap")
            .or_else(|| self.str_prop("NormalWorldMap"))
            .or_else(|| self.str_prop("NormalMap1"))
            .or_else(|| self.str_prop("NormalMap2"))
    }

    /// Primary structure/IOR packed PBR texture (`_IOR`).
    #[must_use]
    pub fn structure_map(&self) -> Option<&str> {
        self.str_prop("StructureMap")
            .or_else(|| self.str_prop("MaterialIORWorldMap"))
            .or_else(|| self.str_prop("MaterialIORMap1"))
            .or_else(|| self.str_prop("MaterialIORMap2"))
    }

    /// Alias for [`Self::structure_map`] returning the `_IOR` (`StructureMap`/`MaterialIORWorldMap`) path.
    #[must_use]
    pub fn ior_map(&self) -> Option<&str> {
        self.structure_map()
    }

    /// True when this `.PRM` material uses the multi-layer `PROCEDURALROAD.PMA` shader, where
    /// `Tiling` (`0.10`) is a world-space scale for `MaterialWorldMap` while `uv0` is road-space.
    #[must_use]
    pub fn is_procedural_road(&self) -> bool {
        self.shader.to_ascii_uppercase().contains("PROCEDURALROAD")
    }

    /// World-space diffuse texture (`MaterialWorldMap`) used as the macro/base asphalt or gravel
    /// layer on `PROCEDURALROAD.PMA` materials.
    #[must_use]
    pub fn world_diffuse_map(&self) -> Option<&str> {
        self.str_prop("MaterialWorldMap")
    }

    /// World-space normal texture (`NormalWorldMap`).
    #[must_use]
    pub fn world_normal_map(&self) -> Option<&str> {
        self.str_prop("NormalWorldMap")
    }

    /// World-space `_IOR` texture (`MaterialIORWorldMap`).
    #[must_use]
    pub fn world_ior_map(&self) -> Option<&str> {
        self.str_prop("MaterialIORWorldMap")
    }

    /// True when `MaterialMap2` holds a masonry/paving road surface (e.g. `RS_COBBLESTONE_*` on
    /// `PT2_SS4_ROAD_15/17/18`) while `MaterialMap1` is only a loose sand/dirt/gravel base and
    /// `MaterialWorldMap` is absent or agrees with the paving surface.
    #[must_use]
    pub fn prefers_secondary_road_map(&self) -> bool {
        let Some(m1) = self.str_prop("MaterialMap1") else {
            return false;
        };
        let Some(m2) = self.str_prop("MaterialMap2") else {
            return false;
        };
        if !is_paving_road_map(m2) || is_paved_or_hard_road_map(m1) || !is_loose_road_map(m1) {
            return false;
        }
        match self.str_prop("MaterialWorldMap") {
            None => true,
            Some(world) => {
                is_paving_road_map(world)
                    || normalized_road_map_stem(world) == normalized_road_map_stem(m2)
            }
        }
    }

    /// Road-space diffuse texture (`MaterialMap1` / `MaterialMap2`) used with `uv0` on procedural roads.
    #[must_use]
    pub fn road_space_diffuse_map(&self) -> Option<&str> {
        if self.prefers_secondary_road_map() {
            self.str_prop("MaterialMap2")
                .or_else(|| self.str_prop("MaterialMap1"))
        } else {
            self.str_prop("MaterialMap1")
                .or_else(|| self.str_prop("MaterialMap2"))
        }
    }

    /// Road-space normal texture (`NormalMap1` / `NormalMap2`).
    #[must_use]
    pub fn road_space_normal_map(&self) -> Option<&str> {
        if self.prefers_secondary_road_map() {
            self.str_prop("NormalMap2")
                .or_else(|| self.str_prop("NormalMap1"))
        } else {
            self.str_prop("NormalMap1")
                .or_else(|| self.str_prop("NormalMap2"))
        }
    }

    /// Road-space `_IOR` texture (`MaterialIORMap1` / `MaterialIORMap2`).
    #[must_use]
    pub fn road_space_ior_map(&self) -> Option<&str> {
        if self.prefers_secondary_road_map() {
            self.str_prop("MaterialIORMap2")
                .or_else(|| self.str_prop("MaterialIORMap1"))
        } else {
            self.str_prop("MaterialIORMap1")
                .or_else(|| self.str_prop("MaterialIORMap2"))
        }
    }

    /// Optional tire-wear overlay diffuse texture (`MaterialTireMap`).
    #[must_use]
    pub fn tire_marks_map(&self) -> Option<&str> {
        self.str_prop("MaterialTireMap")
    }

    /// Optional emissive / self-illumination map (`_EMI`).
    #[must_use]
    pub fn emissive_map(&self) -> Option<&str> {
        self.str_prop("SelfIllumMap")
            .or_else(|| self.str_prop("EmissiveMap"))
    }

    /// RGBA base tint (`DiffuseColor`), defaulting to opaque white `[1, 1, 1, 1]`.
    #[must_use]
    pub fn tint_rgba(&self) -> [f32; 4] {
        self.vec4_prop("DiffuseColor")
            .unwrap_or([1.0, 1.0, 1.0, 1.0])
    }

    /// UV scale and offset `(su, sv, ou, ov)` from `TileUV`, `Tiling`, or `MaskTilingFactor*`.
    #[must_use]
    pub fn uv_tiling(&self) -> [f32; 4] {
        if let Some(val) = self.properties.get("TileUV") {
            match *val {
                PrmMatValue::Vec4(v) => return v,
                PrmMatValue::Vec2([su, sv]) => return [su, sv, 0.0, 0.0],
                PrmMatValue::F32(s) => return [s, s, 0.0, 0.0],
                _ => {}
            }
        }
        if let Some(t) = self.f32_prop("Tiling") {
            return [t, t, 0.0, 0.0];
        }
        if let Some(sv) = self.f32_prop("MaskTilingFactor") {
            let su = self.f32_prop("MaskTilingFactorX").unwrap_or(sv);
            return [su, sv, 0.0, 0.0];
        }
        [1.0, 1.0, 0.0, 0.0]
    }

    /// True when alpha-test cutout is enabled on this material.
    #[must_use]
    pub fn is_alpha_tested(&self) -> bool {
        self.u32_prop("Use AlphaTest").unwrap_or(0) != 0
            || self.u32_prop("AlphaTest").unwrap_or(0) != 0
    }

    fn has_two_sided_flag(&self) -> bool {
        self.u32_prop("TwoSided").unwrap_or(0) != 0
            || self.u32_prop("DoubleSided").unwrap_or(0) != 0
            || self.u32_prop("Use TwoSided").unwrap_or(0) != 0
            || self.u32_prop("NoBackfaceCulling").unwrap_or(0) != 0
    }

    /// True when this material requires two-sided rendering (explicit flag, alpha-tested cutout, or foliage).
    #[must_use]
    pub fn is_two_sided(&self) -> bool {
        self.has_two_sided_flag()
            || self.is_alpha_tested()
            || self.material_class().is_two_sided_default()
    }

    /// Classify this `.PRM` `RMat` shader into a semantic [`WrcgMaterialClass`].
    #[must_use]
    pub fn material_class(&self) -> WrcgMaterialClass {
        let self_illum_enabled = self.u32_prop("Use SelfIllumMap").unwrap_or(0) != 0
            || self.u32_prop("Use SelfIllum").unwrap_or(0) != 0;
        let self_illum_strength = self.f32_prop("SelfIllum").unwrap_or(0.0);
        classify_material(&MaterialClassificationInput {
            shader: &self.shader,
            name: "",
            diffuse_map: self.diffuse_map(),
            secondary_map: self
                .str_prop("MaterialMap1")
                .or_else(|| self.str_prop("MaterialMap2")),
            emissive_map: self.emissive_map(),
            self_illum_strength,
            self_illum_enabled,
            alpha_tested: self.is_alpha_tested(),
            two_sided_switch: self.has_two_sided_flag(),
        })
    }

    /// Extract the full semantic PBR metadata bundle for ACR 0.7 material compilation.
    #[must_use]
    pub fn pbr_metadata(&self) -> WrcgPbrMetadata<'_> {
        let class = self.material_class();
        let alpha_tested = self.is_alpha_tested();
        let two_sided = self.has_two_sided_flag() || alpha_tested || class.is_two_sided_default();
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

fn road_map_filename_upper(uri: &str) -> String {
    let file = uri.rsplit(['/', '\\']).next().unwrap_or(uri);
    file.to_ascii_uppercase()
}

fn is_paving_road_map(uri: &str) -> bool {
    let name = road_map_filename_upper(uri);
    !name.contains("UNPAVE")
        && ["COBBLE", "PAVING", "PAVE", "BRICK"]
            .iter()
            .any(|tok| name.contains(tok))
}

fn is_loose_road_map(uri: &str) -> bool {
    let name = road_map_filename_upper(uri);
    ["SAND", "GRAVEL", "DIRT", "EARTH", "MUD"]
        .iter()
        .any(|tok| name.contains(tok))
}

fn is_paved_or_hard_road_map(uri: &str) -> bool {
    let name = road_map_filename_upper(uri);
    name.contains("ASPHALT") || name.contains("TARMAC") || is_paving_road_map(uri)
}

fn normalized_road_map_stem(uri: &str) -> String {
    let name = road_map_filename_upper(uri);
    let no_ext = name
        .strip_suffix("_DIFF.PTX")
        .or_else(|| name.strip_suffix(".PTX"))
        .unwrap_or(&name);
    no_ext
        .strip_prefix("RS_")
        .or_else(|| no_ext.strip_prefix("WS_"))
        .unwrap_or(no_ext)
        .to_string()
}

/// A single render submesh (`Geom` + `LIST/SGLi`) inside a `.PRM` LOD.
#[derive(Debug, Clone)]
pub struct PrmSubmesh {
    pub geom_index: u32,
    pub material_index: u32,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uv_raw: Vec<[i16; 4]>,
    pub tangents_raw: Vec<[u8; 4]>,
    pub colors_raw: Vec<[u8; 4]>,
    pub wet_raw: Vec<[u8; 4]>,
    pub indices: Vec<u32>,
}

impl PrmSubmesh {
    /// Convert raw `i16` UV channel 0 into floating-point `[u, v]` coordinates.
    pub fn uv0(&self) -> Vec<[f32; 2]> {
        self.uv_raw
            .iter()
            .map(|uv| {
                [
                    f32::from(uv[0]) / KT_UV_SCALE,
                    f32::from(uv[1]) / KT_UV_SCALE,
                ]
            })
            .collect()
    }

    /// Convert raw `i16` UV channel 1 into floating-point `[u, v]` coordinates.
    pub fn uv1(&self) -> Vec<[f32; 2]> {
        self.uv_raw
            .iter()
            .map(|uv| {
                [
                    f32::from(uv[2]) / KT_UV_SCALE,
                    f32::from(uv[3]) / KT_UV_SCALE,
                ]
            })
            .collect()
    }

    /// Return per-vertex colors as `[B, G, R, A]` bytes ready for UE 5.6 `FColorVertexBuffer`
    /// (empty when this submesh has no `vcol` stream).
    #[must_use]
    pub fn colors_bgra(&self) -> Vec<[u8; 4]> {
        self.colors_raw
            .iter()
            .map(|&[r, g, b, a]| [b, g, r, a])
            .collect()
    }
}

/// One LOD level (`LIST/LOD_`) inside a `.PRM` mesh section.
#[derive(Debug, Clone)]
pub struct PrmLod {
    pub lod_index: u32,
    pub submeshes: Vec<PrmSubmesh>,
}

/// One `(Mesh, LIST/LdLi)` section inside a `.PRM` `LIST/MeLi`.
#[derive(Debug, Clone)]
pub struct PrmSection {
    pub transform: Mat4,
    pub lods: Vec<PrmLod>,
}

/// A cooked `PhysX` 3.x (`NXS\x01MESH`) collision mesh + `.PMC` surface material paths from a `.PRM` `Phys` chunk.
#[derive(Debug, Clone)]
pub struct PrmPhysMesh {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_materials: Vec<u16>,
    pub pmc_paths: Vec<String>,
    pub slot_flags: u32,
}

impl PrmPhysMesh {
    /// Extract uppercase `.PMC` filename stems (e.g. `CCAMCBLOCKTARMAC2`) for surface classification.
    pub fn surface_tokens(&self) -> Vec<String> {
        self.pmc_paths
            .iter()
            .map(|p| {
                let file = p.rsplit(['/', '\\']).next().unwrap_or(p);
                file.strip_suffix(".PMC")
                    .or_else(|| file.strip_suffix(".pmc"))
                    .unwrap_or(file)
                    .to_ascii_uppercase()
            })
            .collect()
    }
}

/// Parsed KT Engine `.PRM` road, intersection, or spline-skinned mesh container.
#[derive(Debug, Clone)]
pub struct PrmFile {
    pub materials: Vec<PrmMaterial>,
    pub sections: Vec<PrmSection>,
    pub phys_meshes: Vec<PrmPhysMesh>,
}

impl PrmFile {
    /// Resolve the [`PrmMaterial`] bound to a [`PrmSubmesh`] by `sub.material_index`, falling
    /// back to `materials[0]` only if an index is out of range.
    #[must_use]
    pub fn material_for_submesh(&self, sub: &PrmSubmesh) -> Option<&PrmMaterial> {
        self.materials
            .get(sub.material_index as usize)
            .or_else(|| self.materials.first())
    }
}

/// Parse a KT Engine `.PRM` RIFF container (`RIFF`/`PA__`, `Head`, `RMat`, `LIST/MeLi`, `Phys`).
pub fn read_prm(raw: &[u8]) -> Result<PrmFile> {
    let (form, top) = parse_riff_container(raw)?;
    if &form != b"PA__" {
        bail!(
            "Invalid .PRM RIFF form '{}'",
            String::from_utf8_lossy(&form)
        );
    }

    let mut materials = Vec::new();
    let mut sections = Vec::new();
    let mut phys_meshes = Vec::new();

    for chunk in &top {
        match chunk.id_str() {
            "RMat" => {
                materials = parse_rmat(chunk.payload(raw))?;
            }
            "LIST" if chunk.form_str() == Some("MeLi") => {
                sections = parse_meli(raw, &chunk.children);
            }
            "Phys" => {
                phys_meshes = parse_prm_phys(chunk.payload(raw))?;
            }
            _ => {}
        }
    }

    Ok(PrmFile {
        materials,
        sections,
        phys_meshes,
    })
}

/// Parse a `.PRM` `RMat` chunk, safely stripping up to 8 trailing zero-padding bytes via [`trim_rmat_zero_padding`].
pub fn parse_rmat(data: &[u8]) -> Result<Vec<PrmMaterial>> {
    if data.len() < 4 {
        return Ok(Vec::new());
    }
    let mut pos = 0usize;
    let n_mats = LittleEndian::read_u32(&data[pos..pos + 4]) as usize;
    pos += 4;

    let mut out = Vec::with_capacity(n_mats);
    for _ in 0..n_mats {
        if pos + 8 > data.len() {
            bail!("Truncated RMat material header at {pos}");
        }
        let n_props = LittleEndian::read_u32(&data[pos..pos + 4]) as usize;
        pos += 4;
        let slen = LittleEndian::read_u32(&data[pos..pos + 4]) as usize;
        pos += 4;
        if pos + slen + 1 > data.len() {
            bail!("Truncated RMat shader path at {pos}");
        }
        let shader = String::from_utf8_lossy(&data[pos..pos + slen]).into_owned();
        pos += slen;
        let flags = data[pos];
        pos += 1;

        let mut properties = BTreeMap::new();
        for _ in 0..n_props {
            if pos + 4 > data.len() {
                bail!("Truncated RMat property key len at {pos}");
            }
            let klen = LittleEndian::read_u32(&data[pos..pos + 4]) as usize;
            pos += 4;
            if pos + klen + 4 > data.len() {
                bail!("Truncated RMat property header at {pos}");
            }
            let key = String::from_utf8_lossy(&data[pos..pos + klen]).into_owned();
            pos += klen;
            let vt = LittleEndian::read_u32(&data[pos..pos + 4]);
            pos += 4;
            let val = parse_rmat_value(data, &mut pos, &key, vt)?;
            properties.insert(key, val);
        }

        out.push(PrmMaterial {
            shader,
            flags,
            properties,
        });
    }

    let _ = trim_rmat_zero_padding(data, pos)?;
    Ok(out)
}

fn parse_rmat_value(data: &[u8], pos: &mut usize, key: &str, vt: u32) -> Result<PrmMatValue> {
    let val = match vt {
        0 | 1 => {
            if *pos + 4 > data.len() {
                bail!("Truncated RMat u32 property '{key}'");
            }
            let v = LittleEndian::read_u32(&data[*pos..*pos + 4]);
            *pos += 4;
            PrmMatValue::U32(v)
        }
        2 => {
            if *pos + 4 > data.len() {
                bail!("Truncated RMat f32 property '{key}'");
            }
            let v = LittleEndian::read_f32(&data[*pos..*pos + 4]);
            *pos += 4;
            PrmMatValue::F32(v)
        }
        3 => {
            if *pos + 8 > data.len() {
                bail!("Truncated RMat vec2 property '{key}'");
            }
            let v = [
                LittleEndian::read_f32(&data[*pos..*pos + 4]),
                LittleEndian::read_f32(&data[*pos + 4..*pos + 8]),
            ];
            *pos += 8;
            PrmMatValue::Vec2(v)
        }
        4 | 7 => {
            if *pos + 16 > data.len() {
                bail!("Truncated RMat vec4 property '{key}'");
            }
            let v = [
                LittleEndian::read_f32(&data[*pos..*pos + 4]),
                LittleEndian::read_f32(&data[*pos + 4..*pos + 8]),
                LittleEndian::read_f32(&data[*pos + 8..*pos + 12]),
                LittleEndian::read_f32(&data[*pos + 12..*pos + 16]),
            ];
            *pos += 16;
            PrmMatValue::Vec4(v)
        }
        5 => {
            if *pos + 4 > data.len() {
                bail!("Truncated RMat string len for '{key}'");
            }
            let vlen = LittleEndian::read_u32(&data[*pos..*pos + 4]) as usize;
            *pos += 4;
            if *pos + vlen > data.len() {
                bail!("Truncated RMat string value for '{key}'");
            }
            let s = String::from_utf8_lossy(&data[*pos..*pos + vlen]).into_owned();
            *pos += vlen;
            PrmMatValue::Str(s)
        }
        6 => {
            if *pos + 12 > data.len() {
                bail!("Truncated RMat vec3 property '{key}'");
            }
            let v = [
                LittleEndian::read_f32(&data[*pos..*pos + 4]),
                LittleEndian::read_f32(&data[*pos + 4..*pos + 8]),
                LittleEndian::read_f32(&data[*pos + 8..*pos + 12]),
            ];
            *pos += 12;
            PrmMatValue::Vec3(v)
        }
        other => bail!("Unsupported RMat value type {other} for property '{key}'"),
    };
    Ok(val)
}

fn parse_meli(raw: &[u8], kids: &[RiffChunk]) -> Vec<PrmSection> {
    let mut sections = Vec::new();
    let mut i = 0usize;
    while i < kids.len() {
        if kids[i].id_str() == "Mesh" {
            let mp = kids[i].payload(raw);
            let transform = if mp.len() >= 64 {
                let mut cols = [0.0f32; 16];
                for (k, slot) in cols.iter_mut().enumerate() {
                    *slot = LittleEndian::read_f32(&mp[k * 4..k * 4 + 4]);
                }
                Mat4::from_cols_array(&cols)
            } else {
                Mat4::IDENTITY
            };

            let lods = if i + 1 < kids.len() && kids[i + 1].form_str() == Some("LdLi") {
                let res = parse_ldli(raw, &kids[i + 1].children);
                i += 2;
                res
            } else {
                i += 1;
                Vec::new()
            };
            sections.push(PrmSection { transform, lods });
        } else {
            i += 1;
        }
    }
    sections
}

fn parse_ldli(raw: &[u8], kids: &[RiffChunk]) -> Vec<PrmLod> {
    let mut lods = Vec::new();
    for lod_chunk in kids {
        if lod_chunk.form_str() != Some("LOD_") {
            continue;
        }
        let mut lod_index = lods.len() as u32;
        let mut submeshes = Vec::new();
        for c in &lod_chunk.children {
            if c.id_str() == "LdHe" && c.size >= 4 {
                lod_index = LittleEndian::read_u32(&c.payload(raw)[0..4]);
            } else if c.form_str() == Some("GeLi") {
                submeshes.extend(parse_geli(raw, &c.children));
            }
        }
        lods.push(PrmLod {
            lod_index,
            submeshes,
        });
    }
    lods
}

fn parse_geli(raw: &[u8], kids: &[RiffChunk]) -> Vec<PrmSubmesh> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < kids.len() {
        if kids[i].id_str() == "Geom" {
            let gp = kids[i].payload(raw);
            let geom_index = if gp.len() >= 4 {
                LittleEndian::read_u32(&gp[0..4])
            } else {
                0
            };
            let material_index = if gp.len() >= 12 {
                LittleEndian::read_u32(&gp[8..12])
            } else {
                0
            };

            if i + 1 < kids.len() && kids[i + 1].form_str() == Some("SGLi") {
                if let Some(sub) =
                    parse_sgli(raw, &kids[i + 1].children, geom_index, material_index)
                {
                    out.push(sub);
                }
                i += 2;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

fn decode_prm_uvs(p: &[u8], n_verts: usize) -> Vec<[i16; 4]> {
    if n_verts > 0 && p.len() == n_verts * 8 {
        p.as_chunks::<8>()
            .0
            .iter()
            .map(|b| {
                [
                    LittleEndian::read_i16(&b[0..2]),
                    LittleEndian::read_i16(&b[2..4]),
                    LittleEndian::read_i16(&b[4..6]),
                    LittleEndian::read_i16(&b[6..8]),
                ]
            })
            .collect()
    } else if n_verts > 0 && p.len() == n_verts * 4 {
        p.as_chunks::<4>()
            .0
            .iter()
            .map(|b| {
                [
                    LittleEndian::read_i16(&b[0..2]),
                    LittleEndian::read_i16(&b[2..4]),
                    0,
                    0,
                ]
            })
            .collect()
    } else {
        Vec::new()
    }
}

fn decode_prm_indices(p: &[u8], n_indices: usize) -> Vec<u32> {
    if n_indices > 0 && p.len() == n_indices * 2 {
        p.as_chunks::<2>()
            .0
            .iter()
            .map(|b| u32::from(u16::from_le_bytes(*b)))
            .collect()
    } else if n_indices > 0 && p.len() == n_indices * 4 {
        p.as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    } else if p.len().is_multiple_of(2) {
        p.as_chunks::<2>()
            .0
            .iter()
            .map(|b| u32::from(u16::from_le_bytes(*b)))
            .collect()
    } else {
        Vec::new()
    }
}

fn parse_sgli(
    raw: &[u8],
    kids: &[RiffChunk],
    geom_index: u32,
    material_index: u32,
) -> Option<PrmSubmesh> {
    if kids.is_empty() {
        return None;
    }
    let mut n_verts = 0usize;
    let mut n_indices = 0usize;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uv_raw = Vec::new();
    let mut tangents_raw = Vec::new();
    let mut colors_raw = Vec::new();
    let mut wet_raw = Vec::new();
    let mut indices = Vec::new();

    for c in kids {
        let p = c.payload(raw);
        match c.id_str() {
            "SuGe" if p.len() >= 8 => {
                n_verts = LittleEndian::read_u32(&p[0..4]) as usize;
                n_indices = LittleEndian::read_u32(&p[4..8]) as usize;
            }
            "vpos" => {
                positions = p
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
            "vnor" => {
                normals = p
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| {
                        [
                            f16::from_le_bytes([b[0], b[1]]).to_f32(),
                            f16::from_le_bytes([b[2], b[3]]).to_f32(),
                            f16::from_le_bytes([b[4], b[5]]).to_f32(),
                        ]
                    })
                    .collect();
            }
            "vuvs" => uv_raw = decode_prm_uvs(p, n_verts),
            "vtan" => tangents_raw = p.as_chunks::<4>().0.to_vec(),
            "vcol" => colors_raw = p.as_chunks::<4>().0.to_vec(),
            "vwet" => wet_raw = p.as_chunks::<4>().0.to_vec(),
            "Indx" => indices = decode_prm_indices(p, n_indices),
            _ => {}
        }
    }

    if positions.is_empty() && indices.is_empty() {
        return None;
    }

    Some(PrmSubmesh {
        geom_index,
        material_index,
        positions,
        normals,
        uv_raw,
        tangents_raw,
        colors_raw,
        wet_raw,
        indices,
    })
}

/// Parse a `PhysX` 3.x cooked `NXS\x01MESH` buffer into `(positions, triangles, tri_materials)`.
pub fn parse_physx_nxs_mesh(mb: &[u8]) -> Result<PhysxTriMesh> {
    if mb.len() < 28 || &mb[0..8] != b"NXS\x01MESH" {
        bail!("Invalid PhysX NXS MESH header");
    }
    let _version = LittleEndian::read_u32(&mb[8..12]);
    let _midphase = LittleEndian::read_u32(&mb[12..16]);
    let flags = LittleEndian::read_u32(&mb[16..20]);
    let n_verts = LittleEndian::read_u32(&mb[20..24]) as usize;
    let n_tris = LittleEndian::read_u32(&mb[24..28]) as usize;

    let v_start = 28usize;
    let v_end = v_start + n_verts * 12;
    if v_end > mb.len() {
        bail!("Truncated PhysX NXS MESH vertices");
    }
    let positions: Vec<[f32; 3]> = mb[v_start..v_end]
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

    let is_16bit = (flags & 2) != 0;
    let is_8bit = (flags & 4) != 0;
    let t_start = v_end;
    let (triangles, t_end) = if is_8bit {
        let end = t_start + n_tris * 3;
        if end > mb.len() {
            bail!("Truncated PhysX NXS MESH 8-bit indices");
        }
        let tris = mb[t_start..end]
            .as_chunks::<3>()
            .0
            .iter()
            .map(|b| [u32::from(b[0]), u32::from(b[1]), u32::from(b[2])])
            .collect();
        (tris, end)
    } else if is_16bit {
        let end = t_start + n_tris * 6;
        if end > mb.len() {
            bail!("Truncated PhysX NXS MESH 16-bit indices");
        }
        let tris = mb[t_start..end]
            .as_chunks::<6>()
            .0
            .iter()
            .map(|b| {
                [
                    u32::from(LittleEndian::read_u16(&b[0..2])),
                    u32::from(LittleEndian::read_u16(&b[2..4])),
                    u32::from(LittleEndian::read_u16(&b[4..6])),
                ]
            })
            .collect();
        (tris, end)
    } else {
        let end = t_start + n_tris * 12;
        if end > mb.len() {
            bail!("Truncated PhysX NXS MESH 32-bit indices");
        }
        let tris = mb[t_start..end]
            .as_chunks::<12>()
            .0
            .iter()
            .map(|b| {
                [
                    LittleEndian::read_u32(&b[0..4]),
                    LittleEndian::read_u32(&b[4..8]),
                    LittleEndian::read_u32(&b[8..12]),
                ]
            })
            .collect();
        (tris, end)
    };

    let has_materials = (flags & 1) != 0;
    let tri_materials = if has_materials && t_end + n_tris * 2 <= mb.len() {
        mb[t_end..t_end + n_tris * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect()
    } else {
        vec![0u16; n_tris]
    };

    Ok((positions, triangles, tri_materials))
}

fn parse_prm_phys(pb: &[u8]) -> Result<Vec<PrmPhysMesh>> {
    if pb.len() < 4 {
        return Ok(Vec::new());
    }
    let mut pos = 0usize;
    let n_groups = LittleEndian::read_u32(&pb[pos..pos + 4]) as usize;
    pos += 4;

    let mut out = Vec::with_capacity(n_groups);
    for _ in 0..n_groups {
        if pos + 4 > pb.len() {
            bail!("Truncated PRM Phys group header at {pos}");
        }
        let n_parts = LittleEndian::read_u32(&pb[pos..pos + 4]) as usize;
        pos += 4;

        for _ in 0..n_parts {
            if pos + 4 > pb.len() {
                bail!("Truncated PRM Phys NXS size at {pos}");
            }
            let msz = LittleEndian::read_u32(&pb[pos..pos + 4]) as usize;
            pos += 4;
            if pos + msz > pb.len() {
                bail!("Truncated PRM Phys NXS payload at {pos}");
            }
            let (positions, triangles, tri_materials) = parse_physx_nxs_mesh(&pb[pos..pos + msz])?;
            pos += msz;

            if pos + 4 > pb.len() {
                bail!("Truncated PRM Phys PMC length at {pos}");
            }
            let slen = LittleEndian::read_u32(&pb[pos..pos + 4]) as usize;
            pos += 4;
            if pos + slen > pb.len() {
                bail!("Truncated PRM Phys PMC string at {pos}");
            }
            let pmc = String::from_utf8_lossy(&pb[pos..pos + slen]).into_owned();
            pos += slen;

            let slot_flags = if pos + 4 <= pb.len() {
                let f = LittleEndian::read_u32(&pb[pos..pos + 4]);
                pos += 4;
                f
            } else {
                0
            };

            out.push(PrmPhysMesh {
                positions,
                triangles,
                tri_materials,
                pmc_paths: vec![pmc],
                slot_flags,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npy::read_npz;
    use std::fs;
    use std::path::PathBuf;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
    }

    fn collect_prm_files(root: &std::path::Path) -> Vec<PathBuf> {
        let mut stack = vec![root.to_path_buf()];
        let mut files = Vec::new();
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(dir).unwrap() {
                let p = entry.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else if p
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("prm"))
                {
                    files.push(p);
                }
            }
        }
        files.sort();
        files
    }

    #[test]
    fn prm_oracle_parse_all_panzerplatte_and_verify_render_and_collision() {
        let root = workspace_root();
        let prm_dir = root
            .join("work")
            .join("wrcg_fs")
            .join("COMMON")
            .join("LEVELS")
            .join("SSS_DE_PANZERPLATTE")
            .join("ROADBUILDSTEP");
        let render_oracle = root
            .join("work")
            .join("wrcg")
            .join("panzerplatte")
            .join("render_prm")
            .join("OFF_ROAD_01_lod0.npz");
        let coll_oracle = root
            .join("work")
            .join("wrcg")
            .join("panzerplatte")
            .join("collision_all_prm.npz");

        if !prm_dir.is_dir() || !render_oracle.is_file() || !coll_oracle.is_file() {
            eprintln!("Skipping PRM oracle test (missing fixtures)");
            return;
        }

        // 1. Parse all 57 PRM files under SSS_DE_PANZERPLATTE/ (48 ROADBUILDSTEP + 9 SPLINESPAWNERBUILDSTEP)
        let (road_phys_tris, total_phys_tris, total_pmc_tokens) =
            scan_and_verify_panzerplatte_prms(prm_dir.parent().unwrap());
        assert!(
            total_phys_tris > 100_000,
            "Expected >100k phys tris, got {total_phys_tris}"
        );
        assert!(total_pmc_tokens >= 57);

        // 2. Verify OFF_ROAD_01.2704772247.PRM section 0 LOD 0 against render_prm/OFF_ROAD_01_lod0.npz
        let off1_raw = fs::read(prm_dir.join("OFF_ROAD_01.2704772247.PRM")).unwrap();
        let off1 = read_prm(&off1_raw).unwrap();
        assert_eq!(off1.materials.len(), 4);
        assert_eq!(off1.sections.len(), 2);
        let lod0 = &off1.sections[0].lods[0];
        let v_count: usize = lod0.submeshes.iter().map(|s| s.positions.len()).sum();
        let tri_count: usize = lod0.submeshes.iter().map(|s| s.indices.len() / 3).sum();

        let r_npz = read_npz(&fs::read(&render_oracle).unwrap()).unwrap();
        assert_eq!(r_npz["positions"].shape, vec![v_count, 3]);
        assert_eq!(r_npz["triangles"].shape, vec![tri_count, 3]);

        let exp_pos = r_npz["positions"].as_f32().unwrap();
        let got_v0 = lod0.submeshes[0].positions[0];
        for c in 0..3 {
            assert!((got_v0[c] - exp_pos[c]).abs() < 1e-4);
        }
        let exp_nor = r_npz["normals"].as_f32().unwrap();
        let got_n0 = lod0.submeshes[0].normals[0];
        for c in 0..3 {
            assert!((got_n0[c] - exp_nor[c]).abs() < 1e-3);
        }
        let exp_tris = r_npz["triangles"].as_u32().unwrap();
        assert_eq!(lod0.submeshes[0].indices[0..6], exp_tris[0..6]);

        // 3. Verify PhysX surface token and collision_all_prm.npz triangle count consistency
        assert_eq!(off1.phys_meshes.len(), 2);
        assert_eq!(off1.phys_meshes[0].positions.len(), 909);
        assert_eq!(off1.phys_meshes[0].triangles.len(), 1600);
        assert_eq!(
            off1.phys_meshes[0].surface_tokens(),
            vec!["CCAMCBLOCKTARMAC2".to_string()]
        );

        let c_npz = read_npz(&fs::read(&coll_oracle).unwrap()).unwrap();
        let oracle_tris = c_npz["triangles"].shape[0];
        // collision_all_prm.npz contains the exact ROADBUILDSTEP PhysX triangle set (143,488 tris)
        assert_eq!(
            road_phys_tris, oracle_tris,
            "ROADBUILDSTEP phys tris ({road_phys_tris}) must match collision_all_prm.npz ({oracle_tris})"
        );
    }

    fn scan_and_verify_panzerplatte_prms(level_dir: &std::path::Path) -> (usize, usize, usize) {
        let prm_files = collect_prm_files(level_dir);
        assert_eq!(prm_files.len(), 57);
        let mut road_phys_tris = 0usize;
        let mut total_phys_tris = 0usize;
        let mut total_pmc_tokens = 0usize;
        for p in &prm_files {
            let prm = read_prm(&fs::read(p).unwrap())
                .unwrap_or_else(|e| panic!("Failed to parse {}: {e}", p.display()));
            let is_road = p
                .parent()
                .and_then(|d| d.file_name())
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("ROADBUILDSTEP"));
            if is_road {
                assert!(!prm.materials.is_empty(), "{}: empty RMat", p.display());
                assert!(!prm.sections.is_empty(), "{}: empty MeLi", p.display());
                for sec in &prm.sections {
                    if let Some(lod0) = sec.lods.first() {
                        for sub in &lod0.submeshes {
                            assert!(
                                (sub.material_index as usize) < prm.materials.len(),
                                "{}: LOD0 submesh material_index {} >= materials.len() {}",
                                p.display(),
                                sub.material_index,
                                prm.materials.len()
                            );
                            assert!(prm.material_for_submesh(sub).is_some());
                        }
                    }
                }
            } else {
                assert!(
                    !prm.sections.is_empty() || !prm.phys_meshes.is_empty(),
                    "{}: expected render or collision geometry",
                    p.display()
                );
            }
            for pm in &prm.phys_meshes {
                total_phys_tris += pm.triangles.len();
                if is_road {
                    road_phys_tris += pm.triangles.len();
                }
                total_pmc_tokens += pm.surface_tokens().len();
            }
        }
        (road_phys_tris, total_phys_tris, total_pmc_tokens)
    }

    #[test]
    fn prm_semantic_pbr_metadata_all_panzerplatte_roads() {
        let level_dir = workspace_root()
            .join("work")
            .join("wrcg_fs")
            .join("COMMON")
            .join("LEVELS")
            .join("SSS_DE_PANZERPLATTE");
        if !level_dir.is_dir() {
            eprintln!(
                "Skipping PRM semantic PBR test (missing {})",
                level_dir.display()
            );
            return;
        }

        let prm_files = collect_prm_files(&level_dir);
        assert_eq!(prm_files.len(), 57);

        let mut road_asphalt_mats = 0usize;
        for p in &prm_files {
            let prm = read_prm(&fs::read(p).unwrap()).unwrap();
            for mat in &prm.materials {
                let meta = mat.pbr_metadata();
                assert_eq!(
                    meta.class,
                    WrcgMaterialClass::RoadAsphalt,
                    "{} shader '{}' expected RoadAsphalt",
                    p.display(),
                    mat.shader
                );
                assert!(meta.class.is_road());
                assert!(
                    meta.diffuse_map.is_some_and(|s| s.ends_with("_DIFF.PTX")),
                    "{}: expected _DIFF.PTX, got {:?}",
                    p.display(),
                    meta.diffuse_map
                );
                assert!(
                    meta.normal_map.is_some_and(|s| s.ends_with("_NRM.PTX")),
                    "{}: expected _NRM.PTX, got {:?}",
                    p.display(),
                    meta.normal_map
                );
                assert!(
                    meta.ior_map.is_some_and(|s| s.ends_with("_IOR.PTX")),
                    "{}: expected _IOR.PTX, got {:?}",
                    p.display(),
                    meta.ior_map
                );
                assert!(
                    (meta.uv_tiling[0] - 0.10).abs() < 1e-4
                        && (meta.uv_tiling[1] - 0.10).abs() < 1e-4,
                    "{}: expected 0.10 road tiling, got {:?}",
                    p.display(),
                    meta.uv_tiling
                );
                assert_eq!(meta.tint_rgba, [1.0, 1.0, 1.0, 1.0]);
                assert!(!meta.alpha_tested);
                assert!(!meta.two_sided);
                road_asphalt_mats += 1;
            }
        }
        assert_eq!(road_asphalt_mats, 204);
    }

    #[test]
    fn prm_semantic_road_surface_variants_gravel_and_snow() {
        let mut gravel_props = BTreeMap::new();
        gravel_props.insert(
            "MaterialWorldMap".to_string(),
            PrmMatValue::Str(
                "DATA:/GRAPH/ROADS_PROCEDURAL/GRAVEL/GRAVEL_BRUTE_A_DIFF.PTX".to_string(),
            ),
        );
        gravel_props.insert(
            "NormalWorldMap".to_string(),
            PrmMatValue::Str(
                "DATA:/GRAPH/ROADS_PROCEDURAL/GRAVEL/GRAVEL_BRUTE_A_NRM.PTX".to_string(),
            ),
        );
        gravel_props.insert(
            "MaterialIORWorldMap".to_string(),
            PrmMatValue::Str(
                "DATA:/GRAPH/ROADS_PROCEDURAL/GRAVEL/GRAVEL_BRUTE_A_IOR.PTX".to_string(),
            ),
        );
        gravel_props.insert("Tiling".to_string(), PrmMatValue::F32(0.25));
        let gravel = PrmMaterial {
            shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
            flags: 0,
            properties: gravel_props,
        };
        let g_meta = gravel.pbr_metadata();
        assert_eq!(g_meta.class, WrcgMaterialClass::RoadGravel);
        assert_eq!(g_meta.uv_tiling, [0.25, 0.25, 0.0, 0.0]);
        assert!(g_meta.ior_map.unwrap().ends_with("GRAVEL_BRUTE_A_IOR.PTX"));

        let mut snow_props = BTreeMap::new();
        snow_props.insert(
            "MaterialWorldMap".to_string(),
            PrmMatValue::Str(
                "DATA:/GRAPH/ROADS_PROCEDURAL/SNOW/WS_SNOW_PACKED_DIFF.PTX".to_string(),
            ),
        );
        snow_props.insert(
            "DiffuseColor".to_string(),
            PrmMatValue::Vec4([0.9, 0.95, 1.0, 1.0]),
        );
        let snow = PrmMaterial {
            shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
            flags: 1,
            properties: snow_props,
        };
        let s_meta = snow.pbr_metadata();
        assert_eq!(s_meta.class, WrcgMaterialClass::RoadSnow);
        assert_eq!(s_meta.tint_rgba, [0.9, 0.95, 1.0, 1.0]);
    }

    #[test]
    fn pt06_cobblestone_secondary_road_map_beats_sand_primary_while_asphalt_keeps_primary() {
        let cobble_diff = "DATA:/GRAPH/ROADS_PROCEDURAL/PAVEMENT/TEXTURES/RS_COBBLESTONE_SANDY_BROWN_01_01_DIFF.PTX";
        let cobble_nrm = "DATA:/GRAPH/ROADS_PROCEDURAL/PAVEMENT/TEXTURES/RS_COBBLESTONE_SANDY_BROWN_01_01_NRM.PTX";
        let cobble_ior = "DATA:/GRAPH/ROADS_PROCEDURAL/PAVEMENT/TEXTURES/RS_COBBLESTONE_SANDY_BROWN_01_01_IOR.PTX";
        let cobble_world = "DATA:/GRAPH/ROADS_PROCEDURAL/PAVEMENT/TEXTURES/WS_COBBLESTONE_SANDY_BROWN_01_01_DIFF.PTX";
        let sand_diff = "DATA:/GRAPH/ROADS_PROCEDURAL/GRAVEL/TEXTURES/SAND_B2_DIFF.PTX";
        let sand_nrm = "DATA:/GRAPH/ROADS_PROCEDURAL/GRAVEL/TEXTURES/SAND_B2_NRM.PTX";
        let sand_ior = "DATA:/GRAPH/ROADS_PROCEDURAL/GRAVEL/TEXTURES/SAND_B2_IOR.PTX";

        let cobble = PrmMaterial {
            shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
            flags: 0,
            properties: BTreeMap::from([
                (
                    "MaterialMap1".to_string(),
                    PrmMatValue::Str(sand_diff.to_string()),
                ),
                (
                    "NormalMap1".to_string(),
                    PrmMatValue::Str(sand_nrm.to_string()),
                ),
                (
                    "MaterialIORMap1".to_string(),
                    PrmMatValue::Str(sand_ior.to_string()),
                ),
                (
                    "MaterialMap2".to_string(),
                    PrmMatValue::Str(cobble_diff.to_string()),
                ),
                (
                    "NormalMap2".to_string(),
                    PrmMatValue::Str(cobble_nrm.to_string()),
                ),
                (
                    "MaterialIORMap2".to_string(),
                    PrmMatValue::Str(cobble_ior.to_string()),
                ),
                (
                    "MaterialWorldMap".to_string(),
                    PrmMatValue::Str(cobble_world.to_string()),
                ),
            ]),
        };
        assert!(cobble.prefers_secondary_road_map());
        assert_eq!(cobble.road_space_diffuse_map(), Some(cobble_diff));
        assert_eq!(cobble.road_space_normal_map(), Some(cobble_nrm));
        assert_eq!(cobble.road_space_ior_map(), Some(cobble_ior));

        // Normal asphalt road with dirt wear overlay keeps MaterialMap1.
        let asphalt_diff = "DATA:/GRAPH/ROADS_PROCEDURAL/ASPHALT/TEXTURES/RS_ASPHALT_01_DIFF.PTX";
        let asphalt_nrm = "DATA:/GRAPH/ROADS_PROCEDURAL/ASPHALT/TEXTURES/RS_ASPHALT_01_NRM.PTX";
        let asphalt = PrmMaterial {
            shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
            flags: 0,
            properties: BTreeMap::from([
                (
                    "MaterialMap1".to_string(),
                    PrmMatValue::Str(asphalt_diff.to_string()),
                ),
                (
                    "NormalMap1".to_string(),
                    PrmMatValue::Str(asphalt_nrm.to_string()),
                ),
                (
                    "MaterialMap2".to_string(),
                    PrmMatValue::Str(sand_diff.to_string()),
                ),
            ]),
        };
        assert!(!asphalt.prefers_secondary_road_map());
        assert_eq!(asphalt.road_space_diffuse_map(), Some(asphalt_diff));
        assert_eq!(asphalt.road_space_normal_map(), Some(asphalt_nrm));

        // Asphalt primary with cobblestone secondary patch keeps MaterialMap1.
        let asphalt_plus_cobble = PrmMaterial {
            shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
            flags: 0,
            properties: BTreeMap::from([
                (
                    "MaterialMap1".to_string(),
                    PrmMatValue::Str(asphalt_diff.to_string()),
                ),
                (
                    "MaterialMap2".to_string(),
                    PrmMatValue::Str(cobble_diff.to_string()),
                ),
                (
                    "MaterialWorldMap".to_string(),
                    PrmMatValue::Str(cobble_world.to_string()),
                ),
            ]),
        };
        assert!(!asphalt_plus_cobble.prefers_secondary_road_map());
        assert_eq!(
            asphalt_plus_cobble.road_space_diffuse_map(),
            Some(asphalt_diff)
        );
    }
}
