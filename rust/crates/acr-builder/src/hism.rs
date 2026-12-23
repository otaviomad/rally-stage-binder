//! Binary UE 5.6 `HierarchicalInstancedStaticMeshComponent` (HISM) KD-tree & cluster builder.
//!
//! Matches the exact cooked binary layout verified against
//! `WrcgDePanzerplatte.umap`/`.uexp` (`HISM_SM_Boxthorn01` and all 45 HISM components):
//! - `PerInstanceSMData`: `bCooked (i32 = 1)`, `ElemSize (i32 = 128)`, `Count (i32)`,
//!   followed by `Count` row-vector 4x4 `f64` matrices (`FMatrix44d`, translation in row 3, in cm).
//! - `PerInstanceSMCustomData`: `ElemSize (i32 = 4)`, `Count (i32)`, followed by `Count` `f32` values.
//! - `ClusterTree`: `Prefix (u32 = 0)`, `ElemSize (i32 = 64)`, `Count (i32)`,
//!   followed by `Count` 64-byte `FClusterNode` structs.

use anyhow::{Result, bail};
use glam::Vec3;
use rayon::prelude::*;

/// Exact size of UE 5.6 `FInstancedStaticMeshInstanceData` (`FMatrix44d`, 16 x `f64`).
pub const INSTANCE_MATRIX_BYTES: usize = 128;

/// Exact size of UE 5.6 `FClusterNode` (`BoundMin`, `FirstChild`, `BoundMax`, `LastChild`,
/// `FirstInstance`, `LastInstance`, `MinInstanceScale`, `MaxInstanceScale`).
pub const CLUSTER_NODE_BYTES: usize = 64;

/// Default maximum instances per KD-tree leaf cluster (matches `wr_winter_variants.py` / `vv._kd_order`).
pub const DEFAULT_LEAF_SIZE: usize = 16;

/// Default internal cluster node fanout (matches UE5 `FClusterBuilder`).
pub const DEFAULT_BRANCHING_FACTOR: usize = 16;

/// Single-mesh local bounds (`CacheMeshExtendedBounds` on the HISM component).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshBounds {
    pub origin: Vec3,
    pub box_extent: Vec3,
    pub sphere_radius: f32,
}

impl MeshBounds {
    pub fn new(origin: [f32; 3], box_extent: [f32; 3], sphere_radius: f32) -> Self {
        Self {
            origin: Vec3::from_array(origin),
            box_extent: Vec3::from_array(box_extent),
            sphere_radius,
        }
    }
}

/// Exact 64-byte UE 5.6 `FClusterNode`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterNode {
    pub bound_min: [f32; 3],
    pub first_child: i32,
    pub bound_max: [f32; 3],
    pub last_child: i32,
    pub first_instance: i32,
    pub last_instance: i32,
    pub min_instance_scale: [f32; 3],
    pub max_instance_scale: [f32; 3],
}

impl ClusterNode {
    pub fn is_leaf(&self) -> bool {
        self.first_child < 0 && self.last_child < 0
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < CLUSTER_NODE_BYTES {
            bail!(
                "FClusterNode buffer too short ({} < {CLUSTER_NODE_BYTES})",
                bytes.len()
            );
        }
        let f = |off: usize| read_f32_le(bytes, off);
        let i = |off: usize| read_i32_le(bytes, off);
        Ok(Self {
            bound_min: [f(0)?, f(4)?, f(8)?],
            first_child: i(12)?,
            bound_max: [f(16)?, f(20)?, f(24)?],
            last_child: i(28)?,
            first_instance: i(32)?,
            last_instance: i(36)?,
            min_instance_scale: [f(40)?, f(44)?, f(48)?],
            max_instance_scale: [f(52)?, f(56)?, f(60)?],
        })
    }

    pub fn write_to(&self, out: &mut Vec<u8>) {
        for v in self.bound_min {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.first_child.to_le_bytes());
        for v in self.bound_max {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.last_child.to_le_bytes());
        out.extend_from_slice(&self.first_instance.to_le_bytes());
        out.extend_from_slice(&self.last_instance.to_le_bytes());
        for v in self.min_instance_scale {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.max_instance_scale {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Parsed trailing binary `Extras` payload of a cooked UE 5.6 HISM component export.
#[derive(Debug, Clone, PartialEq)]
pub struct HismExtras {
    /// Bytes preceding the `PerInstanceSMData` bulk header (`bCooked`, `128`, `count`).
    pub prefix: Vec<u8>,
    /// `bCooked` flag preceding `PerInstanceSMData` (typically `1`).
    pub instance_data_cooked: i32,
    /// Row-vector 4x4 `f64` instance transforms (`FMatrix44d`, translation in elements 12..15).
    pub matrices: Vec<[f64; 16]>,
    /// Per-instance custom float data (empty for standard vegetation HISMs).
    pub custom_data: Vec<f32>,
    /// 4-byte prefix between `PerInstanceSMCustomData` and `ClusterTree` bulk array (typically `0`).
    pub cluster_tree_prefix: u32,
    /// Serialized `FClusterNode` tree (node 0 is root).
    pub nodes: Vec<ClusterNode>,
}

impl HismExtras {
    /// Locate and parse the `PerInstanceSMData`, `PerInstanceSMCustomData`, and `ClusterTree`
    /// sections from a cooked HISM component export's trailing bytes (or entire export slice).
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 32 {
            bail!("HISM binary buffer too short ({} bytes)", bytes.len());
        }

        // Parse from the tail backwards: ClusterTree is always at the very end of the export.
        // We scan for the unique valid (cluster_elem_size == 64, cluster_count) where
        // offset + 8 + cluster_count * 64 == bytes.len().
        let mut cluster_hdr_off = None;
        let max_nodes = bytes.len() / CLUSTER_NODE_BYTES;
        for node_count in 0..=max_nodes {
            let tail_bytes = 8 + node_count * CLUSTER_NODE_BYTES;
            if tail_bytes > bytes.len() {
                break;
            }
            let off = bytes.len() - tail_bytes;
            let elem_size = read_i32_le(bytes, off)?;
            let count = read_i32_le(bytes, off + 4)?;
            if elem_size == CLUSTER_NODE_BYTES as i32 && count == node_count as i32 {
                // Verify custom data header + instance data header align cleanly before this offset.
                if off >= 12 {
                    cluster_hdr_off = Some((off, node_count));
                    break;
                }
            }
        }

        let (cluster_off, node_count) = cluster_hdr_off.ok_or_else(|| {
            anyhow::anyhow!("Could not locate UE5 FClusterNode bulk array at end of HISM buffer")
        })?;

        let cluster_tree_prefix = read_u32_le(bytes, cluster_off - 4)?;

        // Scan backwards from cluster_off - 4 for PerInstanceSMCustomData (elem_size == 4).
        let custom_end = cluster_off - 4;
        let mut custom_hdr_off = None;
        let max_custom = custom_end / 4;
        for custom_count in 0..=max_custom {
            let span = 8 + custom_count * 4;
            if span > custom_end {
                break;
            }
            let off = custom_end - span;
            let elem_size = read_i32_le(bytes, off)?;
            let count = read_i32_le(bytes, off + 4)?;
            if elem_size == 4 && count == custom_count as i32 {
                // Validate PerInstanceSMData immediately before `off` (elem_size == 128).
                if let Some((inst_off, inst_count)) = find_instance_header(bytes, off) {
                    custom_hdr_off = Some((off, custom_count, inst_off, inst_count));
                    break;
                }
            }
        }

        let (custom_off, custom_count, inst_off, inst_count) = custom_hdr_off.ok_or_else(|| {
            anyhow::anyhow!("Could not locate PerInstanceSMData/CustomData headers in HISM buffer")
        })?;

        let (prefix_end, instance_data_cooked) = if inst_off >= 4 {
            let cooked = read_i32_le(bytes, inst_off - 4)?;
            (inst_off - 4, cooked)
        } else {
            (inst_off, 1)
        };

        let prefix = bytes[..prefix_end].to_vec();

        let mut matrices = Vec::with_capacity(inst_count);
        let mut pos = inst_off + 8;
        for _ in 0..inst_count {
            let mut m = [0.0f64; 16];
            for slot in &mut m {
                *slot = read_f64_le(bytes, pos)?;
                pos += 8;
            }
            matrices.push(m);
        }

        let mut custom_data = Vec::with_capacity(custom_count);
        let mut cpos = custom_off + 8;
        for _ in 0..custom_count {
            custom_data.push(read_f32_le(bytes, cpos)?);
            cpos += 4;
        }

        let mut nodes = Vec::with_capacity(node_count);
        let mut npos = cluster_off + 8;
        for _ in 0..node_count {
            nodes.push(ClusterNode::parse(&bytes[npos..npos + CLUSTER_NODE_BYTES])?);
            npos += CLUSTER_NODE_BYTES;
        }

        Ok(Self {
            prefix,
            instance_data_cooked,
            matrices,
            custom_data,
            cluster_tree_prefix,
            nodes,
        })
    }

    /// Serialize back to exact UE 5.6 cooked HISM binary layout.
    pub fn to_bytes(&self) -> Vec<u8> {
        let cap = self.prefix.len()
            + 12
            + self.matrices.len() * INSTANCE_MATRIX_BYTES
            + 8
            + self.custom_data.len() * 4
            + 12
            + self.nodes.len() * CLUSTER_NODE_BYTES;
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&self.prefix);
        out.extend_from_slice(&self.instance_data_cooked.to_le_bytes());
        out.extend_from_slice(&(INSTANCE_MATRIX_BYTES as i32).to_le_bytes());
        out.extend_from_slice(&(self.matrices.len() as i32).to_le_bytes());
        for m in &self.matrices {
            for &v in m {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.extend_from_slice(&4i32.to_le_bytes());
        out.extend_from_slice(&(self.custom_data.len() as i32).to_le_bytes());
        for &v in &self.custom_data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.cluster_tree_prefix.to_le_bytes());
        out.extend_from_slice(&(CLUSTER_NODE_BYTES as i32).to_le_bytes());
        out.extend_from_slice(&(self.nodes.len() as i32).to_le_bytes());
        for node in &self.nodes {
            node.write_to(&mut out);
        }
        out
    }
}

fn read_i32_le(bytes: &[u8], off: usize) -> Result<i32> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading i32 at offset {off}"))?;
    Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading u32 at offset {off}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f32_le(bytes: &[u8], off: usize) -> Result<f32> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading f32 at offset {off}"))?;
    Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f64_le(bytes: &[u8], off: usize) -> Result<f64> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading f64 at offset {off}"))?;
    Ok(f64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn find_instance_header(bytes: &[u8], end_off: usize) -> Option<(usize, usize)> {
    let max_inst = end_off / INSTANCE_MATRIX_BYTES;
    for inst_count in 0..=max_inst {
        let span = 8 + inst_count * INSTANCE_MATRIX_BYTES;
        if span > end_off {
            break;
        }
        let off = end_off - span;
        let elem_size = read_i32_le(bytes, off).ok()?;
        let count = read_i32_le(bytes, off + 4).ok()?;
        if elem_size == INSTANCE_MATRIX_BYTES as i32 && count == inst_count as i32 {
            return Some((off, inst_count));
        }
    }
    None
}

/// Configuration for `HismClusterBuilder`.
#[derive(Debug, Clone, Copy)]
pub struct HismBuildConfig {
    pub leaf_size: usize,
    pub branching_factor: usize,
}

impl Default for HismBuildConfig {
    fn default() -> Self {
        Self {
            leaf_size: DEFAULT_LEAF_SIZE,
            branching_factor: DEFAULT_BRANCHING_FACTOR,
        }
    }
}

/// Result of building a HISM spatial KD-tree and cluster hierarchy.
#[derive(Debug, Clone)]
pub struct HismBuiltData {
    /// Instance transforms reordered into spatial KD-tree leaf order.
    pub sorted_matrices: Vec<[f64; 16]>,
    /// UE5 `SortedInstances` property values (`0..n`).
    pub sorted_instances: Vec<i32>,
    /// UE5 `InstanceReorderTable` property values (`0..n`).
    pub instance_reorder_table: Vec<i32>,
    /// Permutation mapping `sorted_idx -> original_idx`.
    pub sorted_to_original: Vec<usize>,
    /// Permutation mapping `original_idx -> sorted_idx`.
    pub original_to_sorted: Vec<usize>,
    /// Top-down BFS-ordered `FClusterNode` tree (index 0 is root).
    pub nodes: Vec<ClusterNode>,
    /// Overall `BuiltInstanceBounds` minimum corner (cm).
    pub built_instance_bounds_min: [f64; 3],
    /// Overall `BuiltInstanceBounds` maximum corner (cm).
    pub built_instance_bounds_max: [f64; 3],
    /// `OcclusionLayerNumNodes` property value (node count in the leaf layer).
    pub occlusion_layer_num_nodes: usize,
    /// Node count per tree level from root (index 0) down to leaves (last).
    pub layer_node_counts: Vec<usize>,
}

impl HismBuiltData {
    /// Serialize the built instances and cluster tree into a UE 5.6 HISM `Extras` payload.
    pub fn to_extras(&self, prefix: Vec<u8>) -> HismExtras {
        HismExtras {
            prefix,
            instance_data_cooked: 1,
            matrices: self.sorted_matrices.clone(),
            custom_data: Vec::new(),
            cluster_tree_prefix: 0,
            nodes: self.nodes.clone(),
        }
    }
}

/// Rayon-parallel HISM spatial KD-tree & cluster tree builder.
pub struct HismClusterBuilder {
    config: HismBuildConfig,
}

impl Default for HismClusterBuilder {
    fn default() -> Self {
        Self::new(HismBuildConfig::default())
    }
}

impl HismClusterBuilder {
    pub fn new(config: HismBuildConfig) -> Self {
        Self {
            config: HismBuildConfig {
                leaf_size: config.leaf_size.max(1),
                branching_factor: config.branching_factor.max(2),
            },
        }
    }

    /// Reorder instances spatially via parallel KD-tree partitioning and construct a
    /// balanced UE 5.6 `FClusterNode` hierarchy + `BuiltInstanceBounds`.
    pub fn build(&self, matrices: &[[f64; 16]], mesh_bounds: MeshBounds) -> HismBuiltData {
        let n = matrices.len();
        if n == 0 {
            return HismBuiltData {
                sorted_matrices: Vec::new(),
                sorted_instances: Vec::new(),
                instance_reorder_table: Vec::new(),
                sorted_to_original: Vec::new(),
                original_to_sorted: Vec::new(),
                nodes: Vec::new(),
                built_instance_bounds_min: [0.0; 3],
                built_instance_bounds_max: [0.0; 3],
                occlusion_layer_num_nodes: 0,
                layer_node_counts: Vec::new(),
            };
        }

        // 1. Extract translation centroids in parallel for KD-tree partitioning.
        let mut indexed: Vec<(usize, [f64; 3])> = matrices
            .par_iter()
            .enumerate()
            .map(|(i, m)| (i, [m[12], m[13], m[14]]))
            .collect();

        // 2. Parallel recursive KD-tree median partitioning down to `leaf_size`.
        let mut leaf_ranges = Vec::new();
        kd_partition_parallel(&mut indexed, 0, self.config.leaf_size, &mut leaf_ranges);

        let sorted_to_original: Vec<usize> = indexed.par_iter().map(|(idx, _)| *idx).collect();
        let mut original_to_sorted = vec![0usize; n];
        for (sorted_idx, &orig_idx) in sorted_to_original.iter().enumerate() {
            original_to_sorted[orig_idx] = sorted_idx;
        }

        let sorted_matrices: Vec<[f64; 16]> = sorted_to_original
            .par_iter()
            .map(|&orig_idx| matrices[orig_idx])
            .collect();

        // 3. Compute exact per-instance world AABBs and per-axis scales in parallel.
        let inst_metrics: Vec<([f32; 3], [f32; 3], [f32; 3])> = sorted_matrices
            .par_iter()
            .map(|m| instance_aabb_and_scale(m, mesh_bounds))
            .collect();

        // 4. Build leaf `ClusterNode`s in parallel from the KD leaf ranges.
        let leaf_nodes: Vec<ClusterNode> = leaf_ranges
            .par_iter()
            .map(|&(start, end)| {
                let mut bmin = [f32::INFINITY; 3];
                let mut bmax = [f32::NEG_INFINITY; 3];
                let mut smin = [f32::INFINITY; 3];
                let mut smax = [f32::NEG_INFINITY; 3];
                for &(lo, hi, sc) in &inst_metrics[start..end] {
                    for a in 0..3 {
                        if lo[a] < bmin[a] {
                            bmin[a] = lo[a];
                        }
                        if hi[a] > bmax[a] {
                            bmax[a] = hi[a];
                        }
                        if sc[a] < smin[a] {
                            smin[a] = sc[a];
                        }
                        if sc[a] > smax[a] {
                            smax[a] = sc[a];
                        }
                    }
                }
                ClusterNode {
                    bound_min: bmin,
                    first_child: -1,
                    bound_max: bmax,
                    last_child: -1,
                    first_instance: start as i32,
                    last_instance: (end - 1) as i32,
                    min_instance_scale: smin,
                    max_instance_scale: smax,
                }
            })
            .collect();

        // 5. Build bottom-up internal layers with fanout `branching_factor`, then flatten top-down.
        let (nodes, layer_node_counts) =
            assemble_cluster_tree(leaf_nodes, self.config.branching_factor);

        let root = nodes[0];
        let built_instance_bounds_min = [
            f64::from(root.bound_min[0]),
            f64::from(root.bound_min[1]),
            f64::from(root.bound_min[2]),
        ];
        let built_instance_bounds_max = [
            f64::from(root.bound_max[0]),
            f64::from(root.bound_max[1]),
            f64::from(root.bound_max[2]),
        ];
        let occlusion_layer_num_nodes = *layer_node_counts.last().unwrap_or(&0);
        let identity_table: Vec<i32> = (0..n as i32).collect();

        HismBuiltData {
            sorted_matrices,
            sorted_instances: identity_table.clone(),
            instance_reorder_table: identity_table,
            sorted_to_original,
            original_to_sorted,
            nodes,
            built_instance_bounds_min,
            built_instance_bounds_max,
            occlusion_layer_num_nodes,
            layer_node_counts,
        }
    }
}

/// Exact world-space AABB and per-axis scale for a row-vector `FMatrix44d` and `MeshBounds`.
#[inline]
pub fn instance_aabb_and_scale(
    m: &[f64; 16],
    bounds: MeshBounds,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let ox = f64::from(bounds.origin.x);
    let oy = f64::from(bounds.origin.y);
    let oz = f64::from(bounds.origin.z);
    let ex = f64::from(bounds.box_extent.x);
    let ey = f64::from(bounds.box_extent.y);
    let ez = f64::from(bounds.box_extent.z);

    // Row-vector transform: p_world = p_local * M_3x3 + row3
    let cx = ox * m[0] + oy * m[4] + oz * m[8] + m[12];
    let cy = ox * m[1] + oy * m[5] + oz * m[9] + m[13];
    let cz = ox * m[2] + oy * m[6] + oz * m[10] + m[14];

    let rx = ex * m[0].abs() + ey * m[4].abs() + ez * m[8].abs();
    let ry = ex * m[1].abs() + ey * m[5].abs() + ez * m[9].abs();
    let rz = ex * m[2].abs() + ey * m[6].abs() + ez * m[10].abs();

    let lo = [(cx - rx) as f32, (cy - ry) as f32, (cz - rz) as f32];
    let hi = [(cx + rx) as f32, (cy + ry) as f32, (cz + rz) as f32];

    let sx = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt() as f32;
    let sy = (m[4] * m[4] + m[5] * m[5] + m[6] * m[6]).sqrt() as f32;
    let sz = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).sqrt() as f32;

    (lo, hi, [sx, sy, sz])
}

/// Parallel recursive KD-tree median split along the widest bounding-box axis.
fn kd_partition_parallel(
    slice: &mut [(usize, [f64; 3])],
    base_offset: usize,
    leaf_size: usize,
    out_ranges: &mut Vec<(usize, usize)>,
) {
    const PARALLEL_THRESHOLD: usize = 2048;

    let len = slice.len();
    if len <= leaf_size {
        if len > 0 {
            out_ranges.push((base_offset, base_offset + len));
        }
        return;
    }

    // Find widest axis of centroid bounding box.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &(_, p) in slice.iter() {
        for a in 0..3 {
            if p[a] < lo[a] {
                lo[a] = p[a];
            }
            if p[a] > hi[a] {
                hi[a] = p[a];
            }
        }
    }
    let spans = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let axis = if spans[0] >= spans[1] && spans[0] >= spans[2] {
        0
    } else if spans[1] >= spans[2] {
        1
    } else {
        2
    };

    let mid = len / 2;
    slice.select_nth_unstable_by(mid, |a, b| a.1[axis].total_cmp(&b.1[axis]));

    let (left, right) = slice.split_at_mut(mid);
    if len >= PARALLEL_THRESHOLD {
        let (mut left_ranges, mut right_ranges) = (Vec::new(), Vec::new());
        rayon::join(
            || kd_partition_parallel(left, base_offset, leaf_size, &mut left_ranges),
            || kd_partition_parallel(right, base_offset + mid, leaf_size, &mut right_ranges),
        );
        out_ranges.extend(left_ranges);
        out_ranges.extend(right_ranges);
    } else {
        kd_partition_parallel(left, base_offset, leaf_size, out_ranges);
        kd_partition_parallel(right, base_offset + mid, leaf_size, out_ranges);
    }
}

/// Build bottom-up internal layers from leaf nodes, then flatten top-down into UE5's
/// `TArray<FClusterNode>` with contiguous `FirstChild..=LastChild` indices.
fn assemble_cluster_tree(
    leaves: Vec<ClusterNode>,
    branching_factor: usize,
) -> (Vec<ClusterNode>, Vec<usize>) {
    // Store layers bottom-up: layers[0] = leaves, layers.last() = [root].
    let mut layers: Vec<Vec<ClusterNode>> = vec![leaves];
    while let Some(child_layer) = layers.last() {
        if child_layer.len() <= 1 {
            break;
        }
        let mut parent_layer = Vec::with_capacity(child_layer.len().div_ceil(branching_factor));
        for chunk in child_layer.chunks(branching_factor) {
            let (Some(first), Some(last)) = (chunk.first(), chunk.last()) else {
                continue;
            };
            let mut bmin = [f32::INFINITY; 3];
            let mut bmax = [f32::NEG_INFINITY; 3];
            let mut smin = [f32::INFINITY; 3];
            let mut smax = [f32::NEG_INFINITY; 3];
            for c in chunk {
                for a in 0..3 {
                    bmin[a] = bmin[a].min(c.bound_min[a]);
                    bmax[a] = bmax[a].max(c.bound_max[a]);
                    smin[a] = smin[a].min(c.min_instance_scale[a]);
                    smax[a] = smax[a].max(c.max_instance_scale[a]);
                }
            }
            parent_layer.push(ClusterNode {
                bound_min: bmin,
                first_child: 0, // patched during top-down flattening
                bound_max: bmax,
                last_child: 0,
                first_instance: first.first_instance,
                last_instance: last.last_instance,
                min_instance_scale: smin,
                max_instance_scale: smax,
            });
        }
        layers.push(parent_layer);
    }

    // Reverse to top-down order: top_down[0] = [root], top_down.last() = leaves.
    layers.reverse();
    let layer_counts: Vec<usize> = layers.iter().map(Vec::len).collect();
    let total_nodes: usize = layer_counts.iter().sum();
    let mut flat = Vec::with_capacity(total_nodes);

    // Compute starting flat index of each layer.
    let mut layer_offsets = Vec::with_capacity(layers.len());
    let mut running = 0usize;
    for &cnt in &layer_counts {
        layer_offsets.push(running);
        running += cnt;
    }

    for (depth, layer) in layers.into_iter().enumerate() {
        let is_leaf_layer = depth + 1 == layer_counts.len();
        if is_leaf_layer {
            flat.extend(layer);
        } else {
            let child_base = layer_offsets[depth + 1];
            let child_count = layer_counts[depth + 1];
            for (i, mut node) in layer.into_iter().enumerate() {
                let fc = i * branching_factor;
                let lc = ((i + 1) * branching_factor).min(child_count) - 1;
                node.first_child = (child_base + fc) as i32;
                node.last_child = (child_base + lc) as i32;
                flat.push(node);
            }
        }
    }

    (flat, layer_counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::time::Instant;

    fn translation_scale_matrix(x: f64, y: f64, z: f64, s: f64) -> [f64; 16] {
        [
            s, 0.0, 0.0, 0.0, // row 0
            0.0, s, 0.0, 0.0, // row 1
            0.0, 0.0, s, 0.0, // row 2
            x, y, z, 1.0, // row 3 (translation)
        ]
    }

    #[test]
    fn cluster_node_binary_round_trip() {
        let node = ClusterNode {
            bound_min: [-23788.836, -22511.16, -920.537],
            first_child: 1,
            bound_max: [23821.408, 22562.836, 1044.349],
            last_child: 2,
            first_instance: 0,
            last_instance: 21,
            min_instance_scale: [0.415, 0.415, 0.415],
            max_instance_scale: [0.823, 0.823, 0.823],
        };
        let mut bytes = Vec::new();
        node.write_to(&mut bytes);
        assert_eq!(bytes.len(), CLUSTER_NODE_BYTES);
        let decoded = ClusterNode::parse(&bytes).unwrap();
        assert_eq!(decoded, node);
    }

    #[test]
    fn build_50k_synthetic_instances_invariants_and_perf() {
        let count = 52_000usize;
        // Deterministic LCG scatter across a 4km x 4km x 200m rally stage (in cm).
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f64 = || -> f64 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };

        let matrices: Vec<[f64; 16]> = (0..count)
            .map(|_| {
                let x = (next_f64() - 0.5) * 400_000.0;
                let y = (next_f64() - 0.5) * 400_000.0;
                let z = (next_f64() - 0.5) * 20_000.0;
                let s = 0.5 + next_f64() * 1.25;
                translation_scale_matrix(x, y, z, s)
            })
            .collect();

        let bounds = MeshBounds::new([0.0, 0.0, 150.0], [120.0, 120.0, 180.0], 250.0);
        let builder = HismClusterBuilder::default();

        let t0 = Instant::now();
        let built = builder.build(&matrices, bounds);
        let elapsed = t0.elapsed();
        eprintln!(
            "HismClusterBuilder: built {count} instances -> {} cluster nodes across {} layers in {:.2?}",
            built.nodes.len(),
            built.layer_node_counts.len(),
            elapsed
        );

        // 1. Instance count and bijection invariants
        assert_eq!(built.sorted_matrices.len(), count);
        assert_eq!(built.sorted_instances.len(), count);
        assert_eq!(built.instance_reorder_table.len(), count);
        for (s_idx, &o_idx) in built.sorted_to_original.iter().enumerate() {
            assert_eq!(built.original_to_sorted[o_idx], s_idx);
        }

        // 2. Root covers all instances [0..=count-1]
        let root = &built.nodes[0];
        assert_eq!(root.first_instance, 0);
        assert_eq!(root.last_instance, (count - 1) as i32);

        // 3. Leaf nodes partition 0..count contiguously with zero gaps or overlaps
        let mut covered = 0i32;
        let mut leaf_count = 0usize;
        let mut avg_leaf_span_x = 0.0f64;
        for node in &built.nodes {
            if node.is_leaf() {
                assert_eq!(node.first_instance, covered);
                assert!(node.last_instance >= node.first_instance);
                assert!(
                    (node.last_instance - node.first_instance + 1) as usize <= DEFAULT_LEAF_SIZE
                );
                covered = node.last_instance + 1;
                leaf_count += 1;
                avg_leaf_span_x += f64::from(node.bound_max[0] - node.bound_min[0]);

                // Verify every instance inside leaf is tightly contained in leaf AABB and scale bounds
                for idx in node.first_instance as usize..=node.last_instance as usize {
                    let (lo, hi, sc) = instance_aabb_and_scale(&built.sorted_matrices[idx], bounds);
                    for a in 0..3 {
                        assert!(lo[a] >= node.bound_min[a] - 1e-3);
                        assert!(hi[a] <= node.bound_max[a] + 1e-3);
                        assert!(sc[a] >= node.min_instance_scale[a] - 1e-5);
                        assert!(sc[a] <= node.max_instance_scale[a] + 1e-5);
                    }
                }
            } else {
                // Internal node bounds must enclose all direct children and span their instances
                let fc = node.first_child as usize;
                let lc = node.last_child as usize;
                assert!(fc <= lc && lc < built.nodes.len());
                assert_eq!(node.first_instance, built.nodes[fc].first_instance);
                assert_eq!(node.last_instance, built.nodes[lc].last_instance);
                for c in &built.nodes[fc..=lc] {
                    for a in 0..3 {
                        assert!(c.bound_min[a] >= node.bound_min[a] - 1e-3);
                        assert!(c.bound_max[a] <= node.bound_max[a] + 1e-3);
                        assert!(c.min_instance_scale[a] >= node.min_instance_scale[a] - 1e-5);
                        assert!(c.max_instance_scale[a] <= node.max_instance_scale[a] + 1e-5);
                    }
                }
            }
        }
        assert_eq!(covered, count as i32);
        assert_eq!(leaf_count, built.occlusion_layer_num_nodes);

        // 4. Spatial partitioning quality: mean leaf X-span must be far smaller than stage width (400,000 cm)
        avg_leaf_span_x /= leaf_count as f64;
        assert!(
            avg_leaf_span_x < 25_000.0,
            "Expected spatially compact KD leaves, got avg X span {avg_leaf_span_x:.1} cm"
        );

        // 5. Binary Extras serialization & round-trip
        let extras = built.to_extras(vec![0xAA, 0xBB, 0xCC, 0xDD]);
        let raw = extras.to_bytes();
        let reparsed = HismExtras::parse(&raw).unwrap();
        assert_eq!(reparsed.matrices.len(), count);
        assert_eq!(reparsed.nodes.len(), built.nodes.len());
        assert_eq!(reparsed.prefix, vec![0xAA, 0xBB, 0xCC, 0xDD]);
    }

    #[test]
    fn oracle_wrcg_de_panzerplatte_hism_parse_and_rebuild() {
        use std::fs::File;
        use std::io::{Read, Seek, SeekFrom};

        let uexp_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../work/acr/mods/selected_stages/legacy/acr/Content/Levels/WrcgDePanzerplatte.uexp");
        if !uexp_path.is_file() {
            return;
        }
        // Read HISM_SM_Boxthorn01 export slice (offset 2100543, size 3431) verified from WrcgDePanzerplatte.umap
        let mut f = File::open(&uexp_path).unwrap();
        f.seek(SeekFrom::Start(2_100_543)).unwrap();
        let mut export_buf = vec![0u8; 3431];
        f.read_exact(&mut export_buf).unwrap();

        let parsed = HismExtras::parse(&export_buf).unwrap();
        assert_eq!(parsed.matrices.len(), 22);
        assert_eq!(parsed.custom_data.len(), 0);
        assert_eq!(parsed.nodes.len(), 3);
        assert_eq!(parsed.nodes[0].first_child, 1);
        assert_eq!(parsed.nodes[0].last_child, 2);
        assert_eq!(parsed.nodes[0].first_instance, 0);
        assert_eq!(parsed.nodes[0].last_instance, 21);
        assert!(parsed.nodes[1].is_leaf());
        assert!(parsed.nodes[2].is_leaf());

        // Byte-exact round-trip of the cooked HISM export!
        let reserialized = parsed.to_bytes();
        assert_eq!(reserialized, export_buf);

        // Rebuild the 22 instances with HismClusterBuilder and verify valid 3-node tree (leaf_size=16 -> 2 leaves + 1 root)
        let built = HismClusterBuilder::default().build(
            &parsed.matrices,
            MeshBounds::new([0.0, 0.0, 50.0], [100.0, 100.0, 100.0], 175.0),
        );
        assert_eq!(built.sorted_matrices.len(), 22);
        assert_eq!(built.nodes.len(), 3);
        assert_eq!(built.nodes[0].first_instance, 0);
        assert_eq!(built.nodes[0].last_instance, 21);
    }
}
