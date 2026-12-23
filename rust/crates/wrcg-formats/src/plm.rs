use anyhow::{Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use glam::{Mat4, Quat, Vec3};
use std::collections::{BTreeMap, HashMap};

use crate::values::parse_semicolon_vec3;

const PLM_HEADER_LEN: usize = 0x80;
const PLM_NODE_STRIDE: usize = 65;
const PLM_PRESET_TABLE_BYTES: usize = 36 * 12; // 16 + 16 + 4 triples of u32 string offsets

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

/// Parsed KT Engine `.PLM` scene hierarchy and reflected component table.
#[derive(Debug, Clone)]
pub struct PlmScene {
    pub version: u32,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub nodes: Vec<PlmNode>,
    pub components: Vec<PlmComponent>,
    id_to_index: HashMap<u32, usize>,
    node_to_comps: HashMap<u32, Vec<usize>>,
}

impl PlmScene {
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

    let str_start = PLM_HEADER_LEN;
    let node_start = str_start + str_size;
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

    let str_table = &raw[str_start..node_start];
    let (nodes, id_to_index) = parse_plm_nodes(raw, node_start, node_count, str_table);
    let (components, node_to_comps) = parse_plm_component_banks(
        raw,
        after_nodes + PLM_PRESET_TABLE_BYTES,
        n_comp_banks,
        str_table,
    )?;

    Ok(PlmScene {
        version,
        bounds_min,
        bounds_max,
        nodes,
        components,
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

type ComponentBankData = (Vec<PlmComponent>, HashMap<u32, Vec<usize>>);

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
        for _ in 0..n_types {
            if cur + 16 > bank_end {
                bail!("Truncated .PLM component class header at 0x{cur:x}");
            }
            let cname_off = LittleEndian::read_u32(&raw[cur..cur + 4]) as usize;
            let n_total = LittleEndian::read_u16(&raw[cur + 4..cur + 6]) as usize;
            let n_scalar = LittleEndian::read_u16(&raw[cur + 6..cur + 8]) as usize;
            let _flags = LittleEndian::read_u32(&raw[cur + 8..cur + 12]);
            let n_inst = LittleEndian::read_u32(&raw[cur + 12..cur + 16]) as usize;
            cur += 16;

            if cur + n_total * 4 > bank_end {
                bail!("Truncated .PLM component field list at 0x{cur:x}");
            }
            let mut field_names = Vec::with_capacity(n_total);
            for k in 0..n_total {
                let foff = LittleEndian::read_u32(&raw[cur + k * 4..cur + k * 4 + 4]) as usize;
                field_names.push(read_cstr(str_table, foff).unwrap_or_default());
            }
            cur += n_total * 4;

            let class_name = read_cstr(str_table, cname_off).unwrap_or_default();
            for _ in 0..n_inst {
                if cur + 8 > bank_end {
                    bail!("Truncated .PLM component instance header at 0x{cur:x}");
                }
                let node_id = LittleEndian::read_u32(&raw[cur..cur + 4]);
                let payload_len = LittleEndian::read_u32(&raw[cur + 4..cur + 8]) as usize;
                cur += 8;
                if cur + payload_len > bank_end {
                    bail!("Truncated .PLM component instance payload at 0x{cur:x}");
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

    Ok((components, node_to_comps))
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
}
