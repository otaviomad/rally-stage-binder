use anyhow::{Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use glam::{Mat4, Quat, Vec3, Vec4};
use std::collections::{BTreeMap, HashMap};

use crate::values::{is_unset_str, parse_semicolon_vec3, parse_semicolon_vec4, resolve_data_uri};

const PLM_HEADER_LEN: usize = 0x80;
const PLM_NODE_STRIDE: usize = 65;
const PLM_PRESET_TABLE_BYTES: usize = 36 * 12; // 16 + 16 + 4 triples of u32 string offsets

/// Lower 24 bits of `PlmNode::unk16` store per-stage selective-load bitmasks (`1 << SelectiveLoadId`).
/// Higher flag bits such as `0x0800_0000` (night lighting / next-gen groups) are not stage masks.
pub const STAGE_SELECTIVE_LOAD_BITS: u32 = 0x00FF_FFFF;

/// Return `true` when a `.PLM` node's `unk16` selective-load mask is active for `stage_mask`.
///
/// - When `stage_mask` is `None`, `u32::MAX`, or has no bits set in `0..24`, all nodes are kept.
/// - Nodes with `unk16 == -1` or zero bits in `0..24` (e.g. `0x0800_0000` shared night-lighting
///   groups) are kept.
/// - Otherwise, the node must share at least one bit in `0..24` with `stage_mask`.
#[must_use]
pub const fn selective_load_mask_matches(node_unk16: i32, stage_mask: Option<u32>) -> bool {
    let Some(mask) = stage_mask else {
        return true;
    };
    if mask == u32::MAX {
        return true;
    }
    let active_bits = mask & STAGE_SELECTIVE_LOAD_BITS;
    if active_bits == 0 || node_unk16 == -1 {
        return true;
    }
    let node_bits = (node_unk16 as u32) & STAGE_SELECTIVE_LOAD_BITS;
    node_bits == 0 || (node_bits & active_bits) != 0
}

/// A single scene graph node from a Kylotonn KT Engine `.PLM` (`PLMB`) file.
#[derive(Debug, Clone)]
pub struct PlmNode {
    pub index: usize,
    pub node_id: u32,
    pub parent_id: u32,
    pub parent_index: Option<usize>,
    pub name: String,
    pub pos: Vec3,
    pub rot_deg: Vec3,
    pub scale: Vec3,
    /// Selective-load bitmask (`-1` means loaded in all stage layouts).
    pub unk16: i32,
    pub child_count: u32,
    pub comp_count: u16,
    pub depth: u16,
    pub flags: u8,
}

/// A reflected KT Engine component instance attached to a [`PlmNode`].
#[derive(Debug, Clone)]
pub struct PlmComponent {
    pub class_name: String,
    pub bank_mask: u32,
    pub node_id: u32,
    /// Scalar reflected `key -> value` pairs (e.g. `Mesh` file path, `Closed`, `Spline to follow`).
    pub fields: BTreeMap<String, String>,
    /// Nested reflected sub-records (e.g. `SplineCP` entries containing `Position`, `Corner`, etc.).
    pub sub_records: Vec<BTreeMap<String, String>>,
}

/// Extracted spline geometry from a `.PLM` scene node (either `Ctrl_*` child nodes or `::Spline` `SplineCP` records).
#[derive(Debug, Clone)]
pub struct PlmSpline {
    pub node_index: usize,
    pub node_id: u32,
    pub name: String,
    pub closed: bool,
    pub control_points: Vec<Vec3>,
}

/// A baked static scene instance from the trailing `.PLM` struct-of-arrays (`SoA`) section
/// (arches, tents, barriers, rocks, and road/shoulder decals with pre-baked 3x4 world transforms).
#[derive(Debug, Clone)]
pub struct PlmStaticInstance {
    pub index: usize,
    pub name: String,
    pub parent_name: Option<String>,
    pub flags: u32,
    /// Per-stage selective-load bitmask from the static hierarchy name table (`0` = global/unmasked).
    pub selective_load_mask: i32,
    pub world_transform: Mat4,
}

/// A reflected component attached to a [`PlmStaticInstance`] in the trailing `.PLM` `SoA` section.
#[derive(Debug, Clone)]
pub struct PlmStaticComponent {
    pub class_name: String,
    pub instance_index: usize,
    pub fields: BTreeMap<String, String>,
}

/// Terrain splat layer descriptor parsed from a `.PLM` `TerrainLayerComponent`.
#[derive(Debug, Clone)]
pub struct PlmTerrainLayer {
    pub index: u8,
    pub name: String,
    pub diffuse_map: Option<String>,
    pub normal_map: Option<String>,
    pub physics_material: Option<String>,
    pub tint_rgba: [f32; 4],
    pub roughness: f32,
    pub specular: f32,
}

/// Kind of planar water body extracted from a `.PLM` scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlmWaterPlaneKind {
    Ocean,
    Lake,
}

/// Extracted planar water surface from a `.PLM` `OceanComponent` or `LakeComponent`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlmWaterPlane {
    pub name: String,
    pub kind: PlmWaterPlaneKind,
    /// World-space center position in WRCG meters (`OceanComponent`: shifted from its rotated
    /// corner anchor by `R * [half_x, half_y, 0]`; `LakeComponent`: node world translation).
    pub position: Vec3,
    /// Authored node rotation in degrees `[pitch, yaw, roll]`.
    pub rot_deg: Vec3,
    /// 4x4 world transform anchored at `position` with unit scale and the node's world rotation.
    pub world_transform: Mat4,
    /// Half-extents `[hx, hy]` in WRCG meters (`OceanComponent`: `Size X/Y * 100 * 0.5`;
    /// `LakeComponent`: `node.scale.x/y.abs() * 0.5`).
    pub half_extents: [f32; 2],
    /// Full `[sx, sy]` dimensions in WRCG meters (`half_extents * 2.0`).
    pub size_m: [f32; 2],
    /// Optional authored water tint RGBA when present (`Base water color` / `Deep Color`).
    pub base_color_rgba: Option<[f32; 4]>,
}

/// WRCG `OceanComponent` `Size X`/`Size Y` multiplier (`1.0` unit = `100.0 m`).
const OCEAN_SIZE_UNIT_M: f32 = 100.0;

/// Vegetation species descriptor parsed from a `.PLM` `GenericInstanceComponent`,
/// mapping `.PWS` vegetation `type_index` (`0..=255`) to its species name and scale range.
#[derive(Debug, Clone)]
pub struct PlmVegetationType {
    pub index: u8,
    pub name: String,
    pub min_scale: f32,
    pub max_scale: f32,
}

/// Parsed KT Engine `.PLM` scene hierarchy, reflected component table, and baked `SoA` static instances.
#[derive(Debug, Clone)]
pub struct PlmScene {
    pub version: u32,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub nodes: Vec<PlmNode>,
    pub components: Vec<PlmComponent>,
    pub static_instances: Vec<PlmStaticInstance>,
    pub static_components: Vec<PlmStaticComponent>,
    id_to_index: HashMap<u32, usize>,
    node_to_comps: HashMap<u32, Vec<usize>>,
}

impl PlmScene {
    #[cfg(test)]
    pub(crate) fn from_parts_for_test(nodes: Vec<PlmNode>, components: Vec<PlmComponent>) -> Self {
        let id_to_index = nodes.iter().map(|n| (n.node_id, n.index)).collect();
        let mut node_to_comps: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, c) in components.iter().enumerate() {
            node_to_comps.entry(c.node_id).or_default().push(i);
        }
        Self {
            version: 16,
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ZERO,
            nodes,
            components,
            static_instances: Vec::new(),
            static_components: Vec::new(),
            id_to_index,
            node_to_comps,
        }
    }

    /// Extract the active stage selective-load bits (`0..24`) for a `.PLM` node, returning `None`
    /// for global/unmasked nodes (`-1` or zero stage bits).
    #[must_use]
    pub fn stage_mask_for_node(&self, node_id: u32) -> Option<u32> {
        let node = self.node_by_id(node_id)?;
        if node.unk16 == -1 {
            return None;
        }
        let bits = (node.unk16 as u32) & STAGE_SELECTIVE_LOAD_BITS;
        (bits != 0).then_some(bits)
    }

    pub fn node_by_id(&self, node_id: u32) -> Option<&PlmNode> {
        self.id_to_index.get(&node_id).map(|&i| &self.nodes[i])
    }

    pub fn node_by_name(&self, name: &str) -> Option<&PlmNode> {
        self.nodes.iter().find(|n| n.name == name)
    }

    pub fn children_of(&self, parent_index: usize) -> Vec<&PlmNode> {
        let Some(parent) = self.nodes.get(parent_index) else {
            return Vec::new();
        };
        let pid = parent.node_id;
        self.nodes.iter().filter(|n| n.parent_id == pid).collect()
    }

    pub fn components_for_node(&self, node_id: u32) -> Vec<&PlmComponent> {
        self.node_to_comps
            .get(&node_id)
            .map(|idxs| idxs.iter().map(|&i| &self.components[i]).collect())
            .unwrap_or_default()
    }

    pub fn components_by_class(&self, class_substr: &str) -> Vec<&PlmComponent> {
        self.components
            .iter()
            .filter(|c| c.class_name.contains(class_substr))
            .collect()
    }

    /// Local transform matrix `T * Rz * Ry * Rx * S` for a single `.PLM` node.
    pub fn node_local_matrix(node: &PlmNode) -> Mat4 {
        let rx = node.rot_deg.x.to_radians();
        let ry = node.rot_deg.y.to_radians();
        let rz = node.rot_deg.z.to_radians();
        let rot = Quat::from_rotation_z(rz) * Quat::from_rotation_y(ry) * Quat::from_rotation_x(rx);
        Mat4::from_scale_rotation_translation(node.scale, rot, node.pos)
    }

    /// World-space 4x4 transform matrix accumulating parent transforms from root to `node_index`.
    pub fn node_world_matrix(&self, node_index: usize) -> Mat4 {
        let mut chain = Vec::new();
        let mut cur = Some(node_index);
        for _ in 0..64 {
            let Some(idx) = cur else {
                break;
            };
            chain.push(idx);
            cur = self.nodes[idx].parent_index;
        }
        let mut mat = Mat4::IDENTITY;
        for &idx in chain.iter().rev() {
            mat *= Self::node_local_matrix(&self.nodes[idx]);
        }
        mat
    }

    /// Pure translational sum of `pos` along the ancestor chain (used by spline-skinned `.PRM` placement).
    pub fn node_chain_offset(&self, node_index: usize) -> Vec3 {
        let mut offset = Vec3::ZERO;
        let mut cur = Some(node_index);
        for _ in 0..64 {
            let Some(idx) = cur else {
                break;
            };
            offset += self.nodes[idx].pos;
            cur = self.nodes[idx].parent_index;
        }
        offset
    }

    /// Extract spline control points for a node from either `::Spline` `SplineCP` sub-records or `Ctrl_*` children.
    pub fn extract_spline(&self, node_index: usize) -> Option<PlmSpline> {
        let node = self.nodes.get(node_index)?;
        let world = self.node_world_matrix(node_index);

        // 1. Check reflected ::Spline component (SplineCP sub-records)
        let mut closed = false;
        let mut cp_from_comp = Vec::new();
        for comp in self.components_for_node(node.node_id) {
            if comp.class_name.ends_with("::Spline") || comp.class_name == "Spline" {
                if let Some(c) = comp.fields.get("Closed") {
                    closed = c == "1" || c.eq_ignore_ascii_case("true");
                }
                for rec in &comp.sub_records {
                    if let Some(pos_str) = rec.get("Position")
                        && let Ok(v) = parse_semicolon_vec3(pos_str)
                    {
                        let local = Vec3::new(v.x as f32, v.y as f32, v.z as f32);
                        cp_from_comp.push(world.transform_point3(local));
                    }
                }
            }
        }
        if !cp_from_comp.is_empty() {
            return Some(PlmSpline {
                node_index,
                node_id: node.node_id,
                name: node.name.clone(),
                closed,
                control_points: cp_from_comp,
            });
        }

        // 2. Fallback: child nodes (e.g. Rc2TrackSpline with Ctrl_0..Ctrl_N / EndLane / EndSpline)
        let children = self.children_of(node_index);
        if children.is_empty() {
            return None;
        }
        let has_track_spline = self
            .components_for_node(node.node_id)
            .iter()
            .any(|c| c.class_name.contains("Spline"))
            || children.iter().any(|c| c.name.starts_with("Ctrl_"));
        if !has_track_spline {
            return None;
        }

        let control_points = children
            .iter()
            .map(|child| self.node_world_matrix(child.index).w_axis.truncate())
            .collect();
        Some(PlmSpline {
            node_index,
            node_id: node.node_id,
            name: node.name.clone(),
            closed,
            control_points,
        })
    }

    /// Enumerate all spline nodes present in this `.PLM` scene.
    pub fn splines(&self) -> Vec<PlmSpline> {
        let mut out = Vec::new();
        for idx in 0..self.nodes.len() {
            let n = &self.nodes[idx];
            let has_spline_comp = self
                .components_for_node(n.node_id)
                .iter()
                .any(|c| c.class_name.contains("Spline"));
            if has_spline_comp && let Some(sp) = self.extract_spline(idx) {
                out.push(sp);
            }
        }
        out
    }

    /// Return the `.PLM` `HeightmapComponent` `"Terrain tilling"` scalar (defaults to `6.0`).
    #[must_use]
    pub fn terrain_tiling(&self) -> f32 {
        for comp in &self.components {
            if comp.class_name.ends_with("::HeightmapComponent")
                && let Some(raw) = comp
                    .fields
                    .get("Terrain tilling")
                    .or_else(|| comp.fields.get("Terrain tiling"))
                && let Ok(val) = raw.trim().parse::<f32>()
                && val.is_finite()
                && val > 0.0
            {
                return val;
            }
        }
        6.0
    }

    /// Extract all `TerrainLayerComponent` definitions mapping `.PWS` splat layer indices (`0..=127`)
    /// to their `.PTX` diffuse/normal textures, `.PMC` physics material, and tint color.
    #[must_use]
    pub fn terrain_layers(&self) -> Vec<PlmTerrainLayer> {
        let mut layers = Vec::new();
        for comp in &self.components {
            if !comp.class_name.ends_with("::TerrainLayerComponent") {
                continue;
            }
            let Some(index) = comp
                .fields
                .get("Index")
                .and_then(|s| s.trim().parse::<u8>().ok())
            else {
                continue;
            };
            let name = self
                .node_by_id(comp.node_id)
                .map_or_else(|| format!("Layer_{index}"), |n| n.name.clone());
            let diffuse_map = comp
                .fields
                .get("Diffuse")
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let normal_map = comp
                .fields
                .get("NormalRough")
                .or_else(|| comp.fields.get("Normal"))
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let physics_material = comp
                .fields
                .get("Physics Material")
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let tint_rgba = comp
                .fields
                .get("Color")
                .and_then(|s| parse_semicolon_vec4(s).ok())
                .map_or([1.0, 1.0, 1.0, 1.0], |v| {
                    [v.x as f32, v.y as f32, v.z as f32, v.w as f32]
                });
            let roughness = comp
                .fields
                .get("Roughness")
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.9);
            let specular = comp
                .fields
                .get("Specular")
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.5);

            layers.push(PlmTerrainLayer {
                index,
                name,
                diffuse_map,
                normal_map,
                physics_material,
                tint_rgba,
                roughness,
                specular,
            });
        }
        layers.sort_by_key(|l| l.index);
        layers
    }

    /// Extract all `GenericInstanceComponent` vegetation species descriptors mapping `.PWS`
    /// vegetation `type_index` values to species names (`Oak_2`, `Bignay`, `Conifer_Low_01_02`,
    /// `spreadmaple`, `Azalea`, `GRASS_CUT`, etc.) and scale bounds.
    #[must_use]
    pub fn vegetation_types(&self) -> Vec<PlmVegetationType> {
        let mut out = Vec::new();
        for comp in &self.components {
            if !comp.class_name.ends_with("::GenericInstanceComponent") {
                continue;
            }
            let Some(index) = comp
                .fields
                .get("Index")
                .and_then(|s| s.trim().parse::<u8>().ok())
            else {
                continue;
            };
            let name = self
                .node_by_id(comp.node_id)
                .map_or_else(|| format!("VegType_{index}"), |n| n.name.clone());
            let min_scale = comp
                .fields
                .get("Min Scale")
                .and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(0.8);
            let max_scale = comp
                .fields
                .get("Max Scale")
                .and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(1.2);
            out.push(PlmVegetationType {
                index,
                name,
                min_scale,
                max_scale,
            });
        }
        out.sort_by_key(|v| v.index);
        out
    }

    /// Map each `.PWS` vegetation `type_index` (`GenericInstanceComponent::Index`) to the
    /// normalized uppercase `.PSI` or `.P3D` virtual path carried by its sibling
    /// `PlayAll::GameServices::Mesh` component on the same `.PLM` node.
    #[must_use]
    pub fn vegetation_asset_uris(&self) -> BTreeMap<u8, String> {
        let mut out = BTreeMap::new();
        for comp in &self.components {
            if !comp.class_name.ends_with("::GenericInstanceComponent") {
                continue;
            }
            let Some(index) = comp
                .fields
                .get("Index")
                .and_then(|s| s.trim().parse::<u8>().ok())
            else {
                continue;
            };
            let uri = self
                .components_for_node(comp.node_id)
                .into_iter()
                .filter(|c| c.class_name.ends_with("::Mesh") || c.class_name == "Mesh")
                .find_map(|c| {
                    c.fields
                        .get("ResourceID")
                        .or_else(|| c.fields.get("Mesh"))
                        .or_else(|| c.fields.get("FileName"))
                        .map(String::as_str)
                        .filter(|raw| {
                            !is_unset_str(raw, true) && !raw.trim().eq_ignore_ascii_case("none")
                        })
                })
                .map(|raw| resolve_data_uri(raw).to_ascii_uppercase());
            if let Some(resolved) = uri {
                out.entry(index).or_insert(resolved);
            }
        }
        out
    }

    /// Extract visible `.PLM` `OceanComponent` and `LakeComponent` planar water bodies active for
    /// `stage_mask`.
    #[must_use]
    pub fn water_planes(&self, stage_mask: Option<u32>) -> Vec<PlmWaterPlane> {
        let mut out = Vec::new();
        for comp in &self.components {
            let kind = if comp.class_name.ends_with("::OceanComponent") {
                PlmWaterPlaneKind::Ocean
            } else if comp.class_name.ends_with("::LakeComponent") {
                PlmWaterPlaneKind::Lake
            } else {
                continue;
            };
            if comp.fields.get("Visible").is_some_and(|v| v.trim() == "0") {
                continue;
            }
            let Some(node) = self.node_by_id(comp.node_id) else {
                continue;
            };
            if !selective_load_mask_matches(node.unk16, stage_mask) {
                continue;
            }
            let world = self.node_world_matrix(node.index);
            let ax = world.x_axis.truncate();
            let ay = world.y_axis.truncate();
            let az = world.z_axis.truncate();
            let rot_basis = Mat4::from_cols(
                ax.normalize_or(Vec3::X).extend(0.0),
                ay.normalize_or(Vec3::Y).extend(0.0),
                az.normalize_or(Vec3::Z).extend(0.0),
                Vec4::W,
            );
            let (size_m, position, base_color_rgba) = match kind {
                PlmWaterPlaneKind::Ocean => {
                    let sx = comp
                        .fields
                        .get("Size X")
                        .and_then(|s| s.trim().parse::<f32>().ok())
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or(1.0)
                        * OCEAN_SIZE_UNIT_M;
                    let sy = comp
                        .fields
                        .get("Size Y")
                        .and_then(|s| s.trim().parse::<f32>().ok())
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or(1.0)
                        * OCEAN_SIZE_UNIT_M;
                    let corner = world.w_axis.truncate();
                    let center =
                        corner + rot_basis.transform_vector3(Vec3::new(sx * 0.5, sy * 0.5, 0.0));
                    let color = comp
                        .fields
                        .get("Base water color")
                        .and_then(|s| parse_semicolon_vec4(s).ok())
                        .map(|v| [v.x as f32, v.y as f32, v.z as f32, v.w as f32]);
                    ([sx, sy], center, color)
                }
                PlmWaterPlaneKind::Lake => {
                    let sx = ax.length().max(0.1);
                    let sy = ay.length().max(0.1);
                    let center = world.w_axis.truncate();
                    let color = comp
                        .fields
                        .get("Ground Color")
                        .or_else(|| comp.fields.get("Deep Color"))
                        .and_then(|s| parse_semicolon_vec4(s).ok())
                        .map(|v| [v.x as f32, v.y as f32, v.z as f32, v.w as f32]);
                    ([sx, sy], center, color)
                }
            };
            let world_transform = Mat4::from_translation(position) * rot_basis;
            out.push(PlmWaterPlane {
                name: node.name.clone(),
                kind,
                position,
                rot_deg: node.rot_deg,
                world_transform,
                half_extents: [size_m[0] * 0.5, size_m[1] * 0.5],
                size_m,
                base_color_rgba,
            });
        }
        out
    }
}

/// Parse a KT Engine `.PLM` (`PLMB`) scene file.
pub fn read_plm(raw: &[u8]) -> Result<PlmScene> {
    if raw.len() < PLM_HEADER_LEN || &raw[0..4] != b"PLMB" {
        bail!("Invalid .PLM magic (expected 'PLMB')");
    }
    let version = LittleEndian::read_u32(&raw[4..8]);
    let bounds_min = Vec3::new(
        LittleEndian::read_f32(&raw[12..16]),
        LittleEndian::read_f32(&raw[16..20]),
        LittleEndian::read_f32(&raw[20..24]),
    );
    let bounds_max = Vec3::new(
        LittleEndian::read_f32(&raw[36..40]),
        LittleEndian::read_f32(&raw[40..44]),
        LittleEndian::read_f32(&raw[44..48]),
    );

    let str_size = LittleEndian::read_u32(&raw[48..52]) as usize;
    let node_count = LittleEndian::read_u32(&raw[52..56]) as usize;
    let node_table_size = LittleEndian::read_u32(&raw[56..60]) as usize;
    let n_comp_banks = LittleEndian::read_u32(&raw[60..64]) as usize;
    // Header u32[18] (`raw[72..76]`) counts 24-byte pre-node records (e.g. external scene refs on
    // multi-stage levels such as `GB_WALESGB`; 0 on single-stage levels such as `SSS_DE_PANZERPLATTE`).
    let pre_node_records = LittleEndian::read_u32(&raw[72..76]) as usize;

    let str_start = PLM_HEADER_LEN;
    let str_end = str_start + str_size;
    let node_start = str_end + pre_node_records * 24;
    let after_nodes = node_start + node_table_size;
    if after_nodes > raw.len() {
        bail!("Truncated .PLM string/node table");
    }
    if node_count * PLM_NODE_STRIDE > node_table_size {
        bail!(
            "PLM node_table_size ({node_table_size}) smaller than node_count * 65 ({})",
            node_count * PLM_NODE_STRIDE
        );
    }

    let str_table = &raw[str_start..str_end];
    let (nodes, id_to_index) = parse_plm_nodes(raw, node_start, node_count, str_table);
    let comp_start = locate_component_banks_start(raw, after_nodes, n_comp_banks, str_table);
    let (components, node_to_comps, after_banks) =
        parse_plm_component_banks(raw, comp_start, n_comp_banks, str_table)?;
    let (static_instances, static_components) = parse_plm_static_soa(raw, after_banks, str_table);

    Ok(PlmScene {
        version,
        bounds_min,
        bounds_max,
        nodes,
        components,
        static_instances,
        static_components,
        id_to_index,
        node_to_comps,
    })
}

fn parse_plm_nodes(
    raw: &[u8],
    node_start: usize,
    node_count: usize,
    str_table: &[u8],
) -> (Vec<PlmNode>, HashMap<u32, usize>) {
    let mut nodes = Vec::with_capacity(node_count);
    let mut id_to_index = HashMap::with_capacity(node_count);

    for i in 0..node_count {
        let nb = &raw[node_start + i * PLM_NODE_STRIDE..node_start + (i + 1) * PLM_NODE_STRIDE];
        let name_off = LittleEndian::read_u32(&nb[0..4]) as usize;
        let node_id = LittleEndian::read_u32(&nb[4..8]);
        let parent_id = LittleEndian::read_u32(&nb[8..12]);
        let unk16 = LittleEndian::read_i32(&nb[16..20]);
        let pos = Vec3::new(
            LittleEndian::read_f32(&nb[20..24]),
            LittleEndian::read_f32(&nb[24..28]),
            LittleEndian::read_f32(&nb[28..32]),
        );
        let rot_deg = Vec3::new(
            LittleEndian::read_f32(&nb[32..36]),
            LittleEndian::read_f32(&nb[36..40]),
            LittleEndian::read_f32(&nb[40..44]),
        );
        let scale = Vec3::new(
            LittleEndian::read_f32(&nb[44..48]),
            LittleEndian::read_f32(&nb[48..52]),
            LittleEndian::read_f32(&nb[52..56]),
        );
        let child_count = LittleEndian::read_u32(&nb[56..60]);
        let comp_count = LittleEndian::read_u16(&nb[60..62]);
        let depth = LittleEndian::read_u16(&nb[62..64]);
        let flags = nb[64];

        id_to_index.insert(node_id, i);
        nodes.push(PlmNode {
            index: i,
            node_id,
            parent_id,
            parent_index: None,
            name: read_cstr(str_table, name_off).unwrap_or_default(),
            pos,
            rot_deg,
            scale,
            unk16,
            child_count,
            comp_count,
            depth,
            flags,
        });
    }

    for node in &mut nodes {
        if node.parent_id != 0 {
            node.parent_index = id_to_index.get(&node.parent_id).copied();
        }
    }

    (nodes, id_to_index)
}

type ComponentBankData = (Vec<PlmComponent>, HashMap<u32, Vec<usize>>, usize);

/// Locate the start of the component banks table after the variable-length preset/weather
/// string-offset table following the node array (`after_nodes`).
///
/// The preset table stores `u32` string-table offsets (usually `36 * 12 = 432` bytes on small
/// stages, or more on multi-stage levels like `GB_WALESGB`). The first component bank begins
/// with `(bank_mask: u32, bank_size: u32, n_types: u32)` followed by a valid class header whose
/// `cname_off` resolves to an ASCII reflected class name (e.g. `PlayAll::...`) and whose
/// `bank_size` fits within `raw`.
fn locate_component_banks_start(
    raw: &[u8],
    after_nodes: usize,
    n_comp_banks: usize,
    str_table: &[u8],
) -> usize {
    let default_start = after_nodes + PLM_PRESET_TABLE_BYTES;
    if n_comp_banks == 0 {
        return default_start;
    }
    if is_valid_bank_start(raw, default_start, n_comp_banks, str_table) {
        return default_start;
    }
    // Step byte-by-byte: `node_table_size` (65 bytes/node) and the variable-length preset/weather
    // table preceding Bank 0 are not 4-byte aligned (observed deltas +594..+4581 across WRCG levels).
    let scan_end = raw.len().saturating_sub(28).min(after_nodes + 65_536);
    let mut pos = after_nodes;
    while pos <= scan_end {
        if is_valid_bank_start(raw, pos, n_comp_banks, str_table) {
            return pos;
        }
        pos += 1;
    }
    default_start
}

fn is_valid_bank_start(raw: &[u8], pos: usize, n_comp_banks: usize, str_table: &[u8]) -> bool {
    if !is_valid_bank_header(raw, pos, str_table) {
        return false;
    }
    if n_comp_banks > 1 {
        let bank_size = LittleEndian::read_u32(&raw[pos + 4..pos + 8]) as usize;
        let next_pos = pos + 12 + bank_size;
        if !is_valid_bank_header(raw, next_pos, str_table) {
            return false;
        }
    }
    true
}

fn is_valid_bank_header(raw: &[u8], pos: usize, str_table: &[u8]) -> bool {
    if pos + 28 > raw.len() {
        return false;
    }
    let bank_mask = LittleEndian::read_u32(&raw[pos..pos + 4]);
    let bank_size = LittleEndian::read_u32(&raw[pos + 4..pos + 8]) as usize;
    let n_types = LittleEndian::read_u32(&raw[pos + 8..pos + 12]) as usize;
    if bank_mask == 0 || bank_size < 16 || n_types == 0 || n_types > 512 {
        return false;
    }
    let bank_end = pos + 12 + bank_size;
    if bank_end > raw.len() {
        return false;
    }
    // Validate first class header inside this bank:
    let cur = pos + 12;
    let cname_off = LittleEndian::read_u32(&raw[cur..cur + 4]) as usize;
    let n_total = LittleEndian::read_u16(&raw[cur + 4..cur + 6]) as usize;
    let n_scalar = LittleEndian::read_u16(&raw[cur + 6..cur + 8]) as usize;
    let n_inst = LittleEndian::read_u32(&raw[cur + 12..cur + 16]) as usize;
    if n_scalar > n_total || n_total > 256 || n_inst == 0 || n_inst > 50_000 {
        return false;
    }
    if cur + 16 + n_total * 4 > bank_end {
        return false;
    }
    let Some(cname) = read_cstr(str_table, cname_off) else {
        return false;
    };
    if !is_plausible_class_name(&cname) {
        return false;
    }
    // Validate field name offsets resolve to printable ASCII strings inside `str_table`.
    for k in 0..n_total {
        let foff = LittleEndian::read_u32(&raw[cur + 16 + k * 4..cur + 20 + k * 4]) as usize;
        let Some(fname) = read_cstr(str_table, foff) else {
            return false;
        };
        if fname.is_empty()
            || fname.len() > 96
            || !fname.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
        {
            return false;
        }
    }
    // Also confirm the first instance's payload fits within bank_end.
    let inst_pos = cur + 16 + n_total * 4;
    if inst_pos + 8 > bank_end {
        return false;
    }
    let payload_len = LittleEndian::read_u32(&raw[inst_pos + 4..inst_pos + 8]) as usize;
    inst_pos + 8 + payload_len <= bank_end
}

fn is_plausible_class_name(cname: &str) -> bool {
    if cname.len() < 4 || cname.len() > 128 {
        return false;
    }
    let Some(first) = cname.bytes().next() else {
        return false;
    };
    if !first.is_ascii_uppercase() {
        return false;
    }
    let valid_chars = cname
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b':');
    if !valid_chars {
        return false;
    }
    cname.contains("::") || cname.bytes().any(|b| b.is_ascii_lowercase())
}

fn parse_plm_component_banks(
    raw: &[u8],
    mut pos: usize,
    n_comp_banks: usize,
    str_table: &[u8],
) -> Result<ComponentBankData> {
    let mut components = Vec::new();
    let mut node_to_comps: HashMap<u32, Vec<usize>> = HashMap::new();

    for _ in 0..n_comp_banks {
        if pos + 12 > raw.len() {
            break;
        }
        let bank_mask = LittleEndian::read_u32(&raw[pos..pos + 4]);
        let bank_size = LittleEndian::read_u32(&raw[pos + 4..pos + 8]) as usize;
        let n_types = LittleEndian::read_u32(&raw[pos + 8..pos + 12]) as usize;
        pos += 12;

        let bank_end = pos + bank_size;
        if bank_end > raw.len() {
            bail!(
                "Truncated .PLM component bank (end {bank_end} > {})",
                raw.len()
            );
        }

        let mut cur = pos;
        for type_idx in 0..n_types {
            if cur + 16 > bank_end {
                bail!(
                    "Truncated .PLM component class header at 0x{cur:x} (type {type_idx}/{n_types}, bank_end 0x{bank_end:x})"
                );
            }
            let cname_off = LittleEndian::read_u32(&raw[cur..cur + 4]) as usize;
            let n_total = LittleEndian::read_u16(&raw[cur + 4..cur + 6]) as usize;
            let n_scalar = LittleEndian::read_u16(&raw[cur + 6..cur + 8]) as usize;
            let _flags = LittleEndian::read_u32(&raw[cur + 8..cur + 12]);
            let n_inst = LittleEndian::read_u32(&raw[cur + 12..cur + 16]) as usize;
            cur += 16;

            if cur + n_total * 4 > bank_end {
                bail!(
                    "Truncated .PLM component field list at 0x{cur:x} (class_off=0x{cname_off:x}, n_total={n_total}, bank_end=0x{bank_end:x})"
                );
            }
            let mut field_names = Vec::with_capacity(n_total);
            for k in 0..n_total {
                let foff = LittleEndian::read_u32(&raw[cur + k * 4..cur + k * 4 + 4]) as usize;
                field_names.push(read_cstr(str_table, foff).unwrap_or_default());
            }
            cur += n_total * 4;

            let class_name = read_cstr(str_table, cname_off).unwrap_or_default();
            for inst_idx in 0..n_inst {
                if cur + 8 > bank_end {
                    bail!("Truncated .PLM component instance header at 0x{cur:x}");
                }
                let node_id = LittleEndian::read_u32(&raw[cur..cur + 4]);
                let payload_len = LittleEndian::read_u32(&raw[cur + 4..cur + 8]) as usize;
                cur += 8;
                if cur + payload_len > bank_end {
                    bail!(
                        "Truncated .PLM component instance payload at 0x{cur:x} (class='{class_name}' type={type_idx}/{n_types} inst={inst_idx}/{n_inst} node_id={node_id} payload_len=0x{payload_len:x} bank_end=0x{bank_end:x} bank_start=0x{pos:x} bank_mask=0x{bank_mask:08x})"
                    );
                }
                let payload = &raw[cur..cur + payload_len];
                cur += payload_len;

                let (fields, sub_records) =
                    parse_component_payload(payload, &field_names, n_scalar, str_table);
                let comp_idx = components.len();
                node_to_comps.entry(node_id).or_default().push(comp_idx);
                components.push(PlmComponent {
                    class_name: class_name.clone(),
                    bank_mask,
                    node_id,
                    fields,
                    sub_records,
                });
            }
        }
        pos = bank_end;
    }

    Ok((components, node_to_comps, pos))
}

/// Parse the trailing baked static-instance & struct-of-arrays (`SoA`) component section that
/// follows the regular component banks in `.PLM` files (storing baked static props, arches,
/// tents, rocks, and road/shoulder `DecalComponent` instances with 3x4 world transforms).
fn parse_plm_static_soa(
    raw: &[u8],
    start: usize,
    str_table: &[u8],
) -> (Vec<PlmStaticInstance>, Vec<PlmStaticComponent>) {
    let mut pos = start;
    if pos + 4 > raw.len() {
        return (Vec::new(), Vec::new());
    }

    // 1. Static hierarchy name table: `cnt1` entries of `(name_off: u32, unk: i32, parent_idx: u32)`.
    let cnt1 = LittleEndian::read_u32(&raw[pos..pos + 4]) as usize;
    pos += 4;
    if cnt1 == 0 || pos + cnt1 * 12 + 4 > raw.len() {
        return (Vec::new(), Vec::new());
    }
    let mut name_table: Vec<(String, i32, u32)> = Vec::with_capacity(cnt1);
    for i in 0..cnt1 {
        let base = pos + i * 12;
        let name_off = LittleEndian::read_u32(&raw[base..base + 4]) as usize;
        let selective_load_mask = LittleEndian::read_i32(&raw[base + 4..base + 8]);
        let parent_idx = LittleEndian::read_u32(&raw[base + 8..base + 12]);
        name_table.push((
            read_cstr(str_table, name_off).unwrap_or_default(),
            selective_load_mask,
            parent_idx,
        ));
    }
    pos += cnt1 * 12;

    // 2. Static instances table: `cnt2` entries of `(tag: u32, row_major_3x4: [f32; 12])` (52 bytes).
    let cnt2 = LittleEndian::read_u32(&raw[pos..pos + 4]) as usize;
    pos += 4;
    if pos + cnt2 * 52 + 4 > raw.len() {
        return (Vec::new(), Vec::new());
    }
    let mut instances = Vec::with_capacity(cnt2);
    for i in 0..cnt2 {
        let base = pos + i * 52;
        let tag = LittleEndian::read_u32(&raw[base..base + 4]);
        let name_idx = (tag & 0x7FFF_FFFF) as usize;
        let (name, selective_load_mask, parent_name) =
            if let Some((n, mask, pidx)) = name_table.get(name_idx) {
                let pname = (*pidx != 0x7FFF_FFFF)
                    .then(|| name_table.get(*pidx as usize).map(|(p, _, _)| p.clone()))
                    .flatten();
                (n.clone(), *mask, pname)
            } else {
                (format!("Static_{i}"), 0, None)
            };
        let mut m = [0.0f32; 12];
        for (k, slot) in m.iter_mut().enumerate() {
            *slot = LittleEndian::read_f32(&raw[base + 4 + k * 4..base + 8 + k * 4]);
        }
        // Row-major 3x4 affine world transform -> column-major `glam::Mat4`.
        let world_transform = Mat4::from_cols(
            Vec4::new(m[0], m[4], m[8], 0.0),
            Vec4::new(m[1], m[5], m[9], 0.0),
            Vec4::new(m[2], m[6], m[10], 0.0),
            Vec4::new(m[3], m[7], m[11], 1.0),
        );
        instances.push(PlmStaticInstance {
            index: i,
            name,
            parent_name,
            flags: tag & 0x8000_0000,
            selective_load_mask,
            world_transform,
        });
    }
    pos += cnt2 * 52;

    // 3. Instance -> component-ref slices (`cnt3 * 8`) & flat component refs (`cnt4 * 8`).
    if pos + 4 > raw.len() {
        return (instances, Vec::new());
    }
    let cnt3 = LittleEndian::read_u32(&raw[pos..pos + 4]) as usize;
    pos += 4;
    if pos + cnt3 * 8 + 4 > raw.len() {
        return (instances, Vec::new());
    }
    pos += cnt3 * 8;

    let cnt4 = LittleEndian::read_u32(&raw[pos..pos + 4]) as usize;
    pos += 4;
    if pos + cnt4 * 8 + 4 > raw.len() {
        return (instances, Vec::new());
    }
    pos += cnt4 * 8;

    // 4. Struct-of-Arrays component blocks (`n_types`).
    let n_types = LittleEndian::read_u32(&raw[pos..pos + 4]) as usize;
    pos += 4;
    let components = parse_soa_component_blocks(raw, &mut pos, n_types, str_table);
    (instances, components)
}

fn parse_soa_component_blocks(
    raw: &[u8],
    pos: &mut usize,
    n_types: usize,
    str_table: &[u8],
) -> Vec<PlmStaticComponent> {
    let mut out = Vec::new();
    for _ in 0..n_types {
        if *pos + 8 > raw.len() {
            break;
        }
        let class_off = LittleEndian::read_u32(&raw[*pos..*pos + 4]) as usize;
        let inst_count = LittleEndian::read_u32(&raw[*pos + 4..*pos + 8]) as usize;
        *pos += 8;
        let class_name = read_cstr(str_table, class_off).unwrap_or_default();

        if *pos + inst_count * 4 + 4 > raw.len() {
            break;
        }
        let mut owners = Vec::with_capacity(inst_count);
        for i in 0..inst_count {
            owners.push(LittleEndian::read_u32(&raw[*pos + i * 4..*pos + i * 4 + 4]) as usize);
        }
        *pos += inst_count * 4;

        let n_fields = LittleEndian::read_u32(&raw[*pos..*pos + 4]) as usize;
        *pos += 4;
        let mut per_inst_fields: Vec<BTreeMap<String, String>> = vec![BTreeMap::new(); inst_count];

        let mut ok = true;
        for _ in 0..n_fields {
            if *pos + 8 > raw.len() {
                ok = false;
                break;
            }
            let field_off = LittleEndian::read_u32(&raw[*pos..*pos + 4]) as usize;
            let bm_len = LittleEndian::read_u32(&raw[*pos + 4..*pos + 8]) as usize;
            *pos += 8;
            let field_name = read_cstr(str_table, field_off).unwrap_or_default();

            if *pos + bm_len + 4 > raw.len() {
                ok = false;
                break;
            }
            let bitmap = &raw[*pos..*pos + bm_len];
            *pos += bm_len;

            let val_count = LittleEndian::read_u32(&raw[*pos..*pos + 4]) as usize;
            *pos += 4;
            if *pos + val_count * 4 > raw.len() {
                ok = false;
                break;
            }
            let val_bytes = &raw[*pos..*pos + val_count * 4];
            *pos += val_count * 4;

            let mut vi = 0usize;
            for (idx, field_map) in per_inst_fields.iter_mut().enumerate() {
                let byte_idx = idx >> 3;
                if byte_idx < bitmap.len()
                    && ((bitmap[byte_idx] >> (idx & 7)) & 1) != 0
                    && vi < val_count
                {
                    let voff = LittleEndian::read_u32(&val_bytes[vi * 4..vi * 4 + 4]) as usize;
                    if let Some(val) = read_cstr(str_table, voff) {
                        field_map.insert(field_name.clone(), val);
                    }
                    vi += 1;
                }
            }
        }
        if !ok {
            break;
        }

        for (instance_index, fields) in owners.into_iter().zip(per_inst_fields) {
            out.push(PlmStaticComponent {
                class_name: class_name.clone(),
                instance_index,
                fields,
            });
        }
    }
    out
}

fn parse_component_payload(
    payload: &[u8],
    field_names: &[String],
    n_scalar: usize,
    str_table: &[u8],
) -> (BTreeMap<String, String>, Vec<BTreeMap<String, String>>) {
    let mut fields = BTreeMap::new();
    let mut sub_records = Vec::new();
    let scalar_count = n_scalar.min(field_names.len());
    let scalar_bytes = scalar_count * 4;
    if payload.len() < scalar_bytes {
        return (fields, sub_records);
    }

    for i in 0..scalar_count {
        let off = LittleEndian::read_u32(&payload[i * 4..i * 4 + 4]) as usize;
        if let Some(val) = read_cstr(str_table, off) {
            fields.insert(field_names[i].clone(), val);
        }
    }

    // Parse nested reflected sub-tables (e.g. `SplineCP`) inside the remainder of the instance payload.
    // Nested tables use the same framing as top-level component classes:
    //   (n_total: u16, n_scalar: u16, flags: u32, n_inst: u32, field_name_offs[n_total],
    //    instances: [(sub_id: u32, rec_size: u32, payload[rec_size])])
    if payload.len() > scalar_bytes {
        parse_nested_subtables(&payload[scalar_bytes..], str_table, &mut sub_records);
    }

    (fields, sub_records)
}

fn parse_nested_subtables(sub: &[u8], str_table: &[u8], out: &mut Vec<BTreeMap<String, String>>) {
    let mut pos = 0usize;
    while pos + 12 <= sub.len() {
        let n_total = LittleEndian::read_u16(&sub[pos..pos + 2]) as usize;
        let n_scalar = LittleEndian::read_u16(&sub[pos + 2..pos + 4]) as usize;
        let _flags = LittleEndian::read_u32(&sub[pos + 4..pos + 8]);
        let n_inst = LittleEndian::read_u32(&sub[pos + 8..pos + 12]) as usize;

        if (1..=32).contains(&n_total)
            && n_scalar <= n_total
            && (1..=65_536).contains(&n_inst)
            && pos + 12 + n_total * 4 <= sub.len()
        {
            let mut names = Vec::with_capacity(n_total);
            let mut valid_names = true;
            for k in 0..n_total {
                let off = LittleEndian::read_u32(&sub[pos + 12 + k * 4..pos + 16 + k * 4]) as usize;
                match read_cstr(str_table, off) {
                    Some(s)
                        if !s.is_empty()
                            && s.len() <= 64
                            && s.bytes().all(|b| b.is_ascii_graphic() || b == b' ') =>
                    {
                        names.push(s);
                    }
                    _ => {
                        valid_names = false;
                        break;
                    }
                }
            }

            if valid_names {
                let mut rpos = pos + 12 + n_total * 4;
                let mut parsed = Vec::with_capacity(n_inst);
                let mut ok = true;
                for _ in 0..n_inst {
                    if rpos + 8 > sub.len() {
                        ok = false;
                        break;
                    }
                    let _sub_id = LittleEndian::read_u32(&sub[rpos..rpos + 4]);
                    let rec_sz = LittleEndian::read_u32(&sub[rpos + 4..rpos + 8]) as usize;
                    rpos += 8;
                    if rec_sz < n_scalar * 4 || rpos + rec_sz > sub.len() {
                        ok = false;
                        break;
                    }
                    let mut map = BTreeMap::new();
                    for (k, name) in names.iter().take(n_scalar).enumerate() {
                        let voff =
                            LittleEndian::read_u32(&sub[rpos + k * 4..rpos + k * 4 + 4]) as usize;
                        if let Some(v) = read_cstr(str_table, voff) {
                            map.insert(name.clone(), v);
                        }
                    }
                    parsed.push(map);
                    rpos += rec_sz;
                }
                if ok && !parsed.is_empty() {
                    out.extend(parsed);
                    pos = rpos;
                    continue;
                }
            }
        }
        pos += 4;
    }
}

fn read_cstr(table: &[u8], off: usize) -> Option<String> {
    if off >= table.len() {
        return None;
    }
    let slice = &table[off..];
    let end = slice.iter().position(|&b| b == 0)?;
    Some(String::from_utf8_lossy(&slice[..end]).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
    }

    #[test]
    fn plm_oracle_panzerplatte_nodes_markers_and_route() {
        let root = workspace_root();
        let plm_path = root
            .join("work")
            .join("wrcg_fs")
            .join("WIN32")
            .join("LEVELS")
            .join("SSS_DE_PANZERPLATTE")
            .join("SSS_DE_PANZERPLATTE.PLM");
        let route_path = root
            .join("work")
            .join("wrcg")
            .join("panzerplatte")
            .join("route.json");
        let markers_path = root
            .join("work")
            .join("wrcg")
            .join("panzerplatte")
            .join("markers.json");

        if !plm_path.is_file() || !route_path.is_file() || !markers_path.is_file() {
            eprintln!("Skipping PLM oracle test (missing fixtures)");
            return;
        }

        let raw = fs::read(&plm_path).unwrap();
        let scene = read_plm(&raw).unwrap();
        assert_eq!(scene.version, 16);
        assert_eq!(scene.nodes.len(), 7232);
        assert!(scene.components.len() > 3000);

        // 1. Verify reflected components exist (Mesh, Spline, WrcRaceStartPosition, Rc2RaceStartingGrid)
        let exact_mesh_count = scene
            .components
            .iter()
            .filter(|c| c.class_name == "PlayAll::GameServices::Mesh")
            .count();
        assert!(
            exact_mesh_count >= 867,
            "Expected >= 867 Mesh components, got {exact_mesh_count}"
        );
        assert!(
            scene
                .components_by_class("PlayAll::GameServices::Mesh")
                .len()
                >= exact_mesh_count
        );
        let spline_comps = scene.components_by_class("PlayAll::GameServices::Spline");
        assert_eq!(spline_comps.len(), 124);
        assert!(
            spline_comps.iter().any(|c| !c.sub_records.is_empty()),
            "Expected parsed SplineCP sub-records"
        );
        assert_eq!(scene.components_by_class("WrcRaceStartPosition").len(), 1);

        // 1b. Verify baked SoA static instances (1,708), static Mesh (1,060), static Decal (639),
        // and TerrainLayerComponent (11 layers, tiling = 6.0)
        assert_eq!(scene.static_instances.len(), 1708);
        let static_meshes = scene
            .static_components
            .iter()
            .filter(|c| c.class_name == "PlayAll::GameServices::Mesh")
            .count();
        let static_decals = scene
            .static_components
            .iter()
            .filter(|c| c.class_name == "PlayAll::GameServices::DecalComponent")
            .count();
        assert_eq!(static_meshes, 1060);
        assert_eq!(static_decals, 639);
        assert_eq!(scene.static_instances[0].name, "Arch_Opel");
        let layers = scene.terrain_layers();
        assert_eq!(layers.len(), 11);
        assert!((scene.terrain_tiling() - 6.0).abs() < 1e-4);
        assert!(layers.iter().any(|l| l.index == 2 && l.name == "Grass_2"));
        assert!(layers.iter().any(|l| l.index == 15 && l.name == "Tarmac"));

        // 2. Verify markers.json oracle: Start_Pos (node 678) & ENDING_PART01 (node 6283)
        let markers: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&markers_path).unwrap()).unwrap();
        verify_plm_markers(&scene, &markers);

        // 3. Verify route.json oracle: SS1_TrackSpline 158 control points!
        let route: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&route_path).unwrap()).unwrap();
        verify_plm_route(&scene, &route);
    }

    fn verify_plm_markers(scene: &PlmScene, markers: &serde_json::Value) {
        let sp = &markers["grids_and_checkpoints"][0];
        let sp_idx = sp["node_index"].as_u64().unwrap() as usize;
        let sp_node = &scene.nodes[sp_idx];
        assert_eq!(sp_node.name, sp["name"].as_str().unwrap());
        let sp_parent = &scene.nodes[sp_node.parent_index.unwrap()];
        assert_eq!(sp_parent.name, sp["parent"].as_str().unwrap());
        let sp_world = scene.node_world_matrix(sp_idx).w_axis.truncate();
        let exp_pos = sp["pos"].as_array().unwrap();
        for axis in 0..3 {
            let exp = exp_pos[axis].as_f64().unwrap() as f32;
            let got = [sp_world.x, sp_world.y, sp_world.z][axis];
            assert!(
                (got - exp).abs() < 0.01,
                "Start_Pos axis {axis} mismatch: got {got}, expected {exp}"
            );
        }

        let end_m = &markers["start_end_nodes"][0];
        let end_idx = end_m["node_index"].as_u64().unwrap() as usize;
        let end_node = &scene.nodes[end_idx];
        assert_eq!(end_node.name, end_m["name"].as_str().unwrap());
        let exp_end = end_m["pos"].as_array().unwrap();
        for axis in 0..3 {
            let exp = exp_end[axis].as_f64().unwrap() as f32;
            let got = [end_node.pos.x, end_node.pos.y, end_node.pos.z][axis];
            assert!(
                (got - exp).abs() < 0.01,
                "ENDING_PART01 axis {axis} mismatch: got {got}, expected {exp}"
            );
        }
    }

    fn verify_plm_route(scene: &PlmScene, route: &serde_json::Value) {
        let route_name = route["node"].as_str().unwrap();
        let route_node = scene
            .node_by_name(route_name)
            .expect("missing SS1_TrackSpline");
        let spline = scene
            .extract_spline(route_node.index)
            .expect("failed to extract spline");
        let exp_cps = route["control_points"].as_array().unwrap();
        assert_eq!(spline.control_points.len(), exp_cps.len());
        for (i, (got, exp_v)) in spline.control_points.iter().zip(exp_cps.iter()).enumerate() {
            let arr = exp_v["xyz"].as_array().unwrap();
            let exp = Vec3::new(
                arr[0].as_f64().unwrap() as f32,
                arr[1].as_f64().unwrap() as f32,
                arr[2].as_f64().unwrap() as f32,
            );
            assert!(
                (*got - exp).length() < 0.05,
                "Control point {i} mismatch: got {got:?}, expected {exp:?}"
            );
        }
    }

    fn test_plm_node(index: usize, node_id: u32, name: &str) -> PlmNode {
        PlmNode {
            index,
            node_id,
            parent_id: 0,
            parent_index: None,
            name: name.into(),
            pos: Vec3::ZERO,
            rot_deg: Vec3::ZERO,
            scale: Vec3::ONE,
            unk16: -1,
            child_count: 0,
            comp_count: 2,
            depth: 0,
            flags: 0,
        }
    }

    fn test_plm_comp(class_name: &str, node_id: u32, fields: &[(&str, &str)]) -> PlmComponent {
        PlmComponent {
            class_name: class_name.into(),
            bank_mask: 0xFFFF_FFFF,
            node_id,
            fields: fields.iter().map(|&(k, v)| (k.into(), v.into())).collect(),
            sub_records: Vec::new(),
        }
    }

    #[test]
    fn vegetation_asset_uris_maps_sibling_mesh_and_preserves_types() {
        let nodes = vec![
            test_plm_node(0, 100, "Mesquite"),
            test_plm_node(1, 101, "Placeholder"),
            test_plm_node(2, 102, "Cactus"),
        ];
        let gic = "PlayAll::Game::GenericInstanceComponent";
        let mesh = "PlayAll::GameServices::Mesh";
        let components = vec![
            test_plm_comp(
                gic,
                100,
                &[("Index", "24"), ("Min Scale", "0.8"), ("Max Scale", "1.1")],
            ),
            test_plm_comp(
                mesh,
                100,
                &[(
                    "ResourceID",
                    "DATA:/Graph/Vegetations_Houdini/Tree/Mesquite/Mesquite_01.psi",
                )],
            ),
            test_plm_comp(gic, 101, &[("Index", "9")]),
            test_plm_comp(mesh, 101, &[("ResourceID", "None")]),
            test_plm_comp(gic, 102, &[("Index", "5")]),
            test_plm_comp(
                mesh,
                102,
                &[(
                    "Mesh",
                    "DATA:/GRAPH/VEGETATIONS/PLANTS/CACTUS/MESH/CACTUS_MX_01_01.P3D",
                )],
            ),
        ];
        let id_to_index = nodes.iter().map(|n| (n.node_id, n.index)).collect();
        let mut node_to_comps: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, c) in components.iter().enumerate() {
            node_to_comps.entry(c.node_id).or_default().push(i);
        }
        let scene = PlmScene {
            version: 16,
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ZERO,
            nodes,
            components,
            static_instances: Vec::new(),
            static_components: Vec::new(),
            id_to_index,
            node_to_comps,
        };

        let types = scene.vegetation_types();
        assert_eq!(types.len(), 3);
        assert_eq!(types[0].index, 5);
        assert_eq!(types[2].index, 24);
        assert_eq!(types[2].name, "Mesquite");

        let uris = scene.vegetation_asset_uris();
        assert_eq!(uris.len(), 2);
        assert_eq!(
            uris.get(&24).map(String::as_str),
            Some("WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/MESQUITE/MESQUITE_01.PSI")
        );
        assert_eq!(
            uris.get(&5).map(String::as_str),
            Some("WIN32/GRAPH/VEGETATIONS/PLANTS/CACTUS/MESH/CACTUS_MX_01_01.P3D")
        );
        assert!(!uris.contains_key(&9));
    }

    #[test]
    fn locate_bank_start_accepts_unaligned_ktu_and_wrc_banks() {
        let mut str_table = Vec::new();
        let add_str = |tbl: &mut Vec<u8>, s: &str| -> u32 {
            let off = tbl.len() as u32;
            tbl.extend_from_slice(s.as_bytes());
            tbl.push(0);
            off
        };
        let cls0 = add_str(&mut str_table, "KTUCameraFixed");
        let f0 = add_str(&mut str_table, "FOV");
        let val0 = add_str(&mut str_table, "60");
        let cls1 = add_str(&mut str_table, "WrcScenaricCameraGeneratorSettings");
        let f1 = add_str(&mut str_table, "Enabled");
        let val1 = add_str(&mut str_table, "1");

        // Build two back-to-back component banks placed at an unaligned offset (+271 bytes)
        let build_bank = |mask: u32, cls_off: u32, field_off: u32, val_off: u32| -> Vec<u8> {
            let mut body = Vec::new();
            body.extend_from_slice(&cls_off.to_le_bytes());
            body.extend_from_slice(&1u16.to_le_bytes()); // n_total
            body.extend_from_slice(&1u16.to_le_bytes()); // n_scalar
            body.extend_from_slice(&0u32.to_le_bytes()); // flags
            body.extend_from_slice(&1u32.to_le_bytes()); // n_inst
            body.extend_from_slice(&field_off.to_le_bytes());
            body.extend_from_slice(&42u32.to_le_bytes()); // node_id
            body.extend_from_slice(&4u32.to_le_bytes()); // payload_len
            body.extend_from_slice(&val_off.to_le_bytes());
            let mut bank = Vec::new();
            bank.extend_from_slice(&mask.to_le_bytes());
            bank.extend_from_slice(&(body.len() as u32).to_le_bytes());
            bank.extend_from_slice(&1u32.to_le_bytes()); // n_types
            bank.extend_from_slice(&body);
            bank
        };

        let mut raw = vec![0x02u8; 271]; // unaligned preset/weather prefix (271 % 4 == 3)
        raw.extend_from_slice(&build_bank(0xFFFF_FFFF, cls0, f0, val0));
        raw.extend_from_slice(&build_bank(0x0000_0001, cls1, f1, val1));

        let found = locate_component_banks_start(&raw, 0, 2, &str_table);
        assert_eq!(found, 271);
        let (comps, _, end) = parse_plm_component_banks(&raw, found, 2, &str_table).unwrap();
        assert_eq!(comps.len(), 2);
        assert_eq!(comps[0].class_name, "KTUCameraFixed");
        assert_eq!(comps[1].class_name, "WrcScenaricCameraGeneratorSettings");
        assert_eq!(end, raw.len());
    }

    #[test]
    fn selective_load_mask_matches_stage_bits_and_preserves_flag_bits() {
        // Unfiltered / global stage masks keep everything.
        assert!(selective_load_mask_matches(0x01, None));
        assert!(selective_load_mask_matches(0x01, Some(u32::MAX)));
        assert!(selective_load_mask_matches(0x01, Some(0x0800_0000)));
        assert!(selective_load_mask_matches(-1, Some(0x10)));

        // Pure high-bit flag nodes (0x0800_0000 night lighting with zero stage bits) stay active.
        assert!(selective_load_mask_matches(0x0800_0000, Some(0x10)));

        // Exact stage matching (MX SS1 = 0x10 drops ES1 = 0x01 and SS1R = 0x20, keeps 0x10/0x33).
        assert!(!selective_load_mask_matches(0x01, Some(0x10)));
        assert!(!selective_load_mask_matches(0x20, Some(0x10)));
        assert!(selective_load_mask_matches(0x10, Some(0x10)));
        assert!(selective_load_mask_matches(0x33, Some(0x10)));

        // Combined high flag bit + stage bits (KE SS2/KE_SS2_GRAPH = 0x0800_00c3) still filters
        // by its lower 24 stage bits.
        assert!(!selective_load_mask_matches(
            0x0800_00c3_u32 as i32,
            Some(0x10)
        ));
        assert!(selective_load_mask_matches(
            0x0800_00c3_u32 as i32,
            Some(0x40)
        ));
    }

    #[test]
    fn parse_plm_static_soa_preserves_selective_load_mask() {
        let mut str_table = Vec::new();
        let add_str = |tbl: &mut Vec<u8>, s: &str| -> u32 {
            let off = tbl.len() as u32;
            tbl.extend_from_slice(s.as_bytes());
            tbl.push(0);
            off
        };
        let entries = [
            (add_str(&mut str_table, "Rock_Global"), 0i32),
            (add_str(&mut str_table, "Stick_SS1"), 0x10),
            (add_str(&mut str_table, "BarrierCrowd_01"), 0x20),
            (add_str(&mut str_table, "SmallHighway_Mid"), 0x3f),
        ];

        let mut raw = Vec::new();
        raw.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (name_off, mask) in entries {
            raw.extend_from_slice(&name_off.to_le_bytes());
            raw.extend_from_slice(&mask.to_le_bytes());
            raw.extend_from_slice(&0x7FFF_FFFFu32.to_le_bytes()); // no parent
        }
        raw.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for i in 0..entries.len() {
            raw.extend_from_slice(&(i as u32).to_le_bytes());
            for v in [
                1.0f32, 0.0, 0.0, i as f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            ] {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        // Empty cnt3, cnt4, n_types.
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&0u32.to_le_bytes());

        let (instances, comps) = parse_plm_static_soa(&raw, 0, &str_table);
        assert!(comps.is_empty());
        assert_eq!(instances.len(), 4);
        let masks: Vec<(&str, i32)> = instances
            .iter()
            .map(|inst| (inst.name.as_str(), inst.selective_load_mask))
            .collect();
        assert_eq!(
            masks,
            vec![
                ("Rock_Global", 0x00),
                ("Stick_SS1", 0x10),
                ("BarrierCrowd_01", 0x20),
                ("SmallHighway_Mid", 0x3f),
            ]
        );
    }

    #[test]
    fn water_planes_centers_rotated_ocean_extracts_lake_and_filters_hidden_or_masked() {
        let mut ocean_node = test_plm_node(0, 10, "Ocean_Rot");
        ocean_node.pos = Vec3::new(100.0, 200.0, 50.0);
        ocean_node.rot_deg = Vec3::new(0.0, 0.0, 90.0);
        let mut lake_node = test_plm_node(1, 11, "ROADLAKE_1");
        lake_node.pos = Vec3::new(-10.0, 20.0, 30.0);
        lake_node.scale = Vec3::new(14.0, 18.0, 1.0);
        let hidden_node = test_plm_node(2, 12, "Ocean_Hidden");
        let mut masked_node = test_plm_node(3, 13, "Ocean_SS2");
        masked_node.unk16 = 0x20;
        let scene = PlmScene::from_parts_for_test(
            vec![ocean_node, lake_node, hidden_node, masked_node],
            vec![
                test_plm_comp(
                    "PlayAll::GameServices::OceanComponent",
                    10,
                    &[
                        ("Size X", "2"),
                        ("Size Y", "4"),
                        ("Visible", "1"),
                        ("Base water color", "0.1;0.2;0.3;1"),
                    ],
                ),
                test_plm_comp(
                    "PlayAll::GameServices::LakeComponent",
                    11,
                    &[("Visible", "1"), ("Ground Color", "0.4;0.3;0.2;1")],
                ),
                test_plm_comp(
                    "PlayAll::GameServices::OceanComponent",
                    12,
                    &[("Size X", "1"), ("Size Y", "1"), ("Visible", "0")],
                ),
                test_plm_comp(
                    "PlayAll::GameServices::OceanComponent",
                    13,
                    &[("Size X", "1"), ("Size Y", "1"), ("Visible", "1")],
                ),
            ],
        );

        let planes = scene.water_planes(Some(0x10));
        assert_eq!(planes.len(), 2);
        let ocean = &planes[0];
        assert_eq!(ocean.kind, PlmWaterPlaneKind::Ocean);
        assert_eq!(ocean.size_m, [200.0, 400.0]);
        assert_eq!(ocean.half_extents, [100.0, 200.0]);
        // +90 deg yaw rotates local center offset (100, 200) -> (-200, 100).
        assert!((ocean.position - Vec3::new(-100.0, 300.0, 50.0)).length() < 1e-3);
        assert_eq!(ocean.base_color_rgba, Some([0.1, 0.2, 0.3, 1.0]));

        let lake = &planes[1];
        assert_eq!(lake.kind, PlmWaterPlaneKind::Lake);
        assert_eq!(lake.size_m, [14.0, 18.0]);
        assert_eq!(lake.half_extents, [7.0, 9.0]);
        assert!((lake.position - Vec3::new(-10.0, 20.0, 30.0)).length() < 1e-3);
    }
}
