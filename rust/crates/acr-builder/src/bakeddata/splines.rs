//! ACR 0.7 `BakedSplinesData` (`AISplineData`) and `DataLayerToSplineDataIndices`.
//!
//! Matches the exact UE 5.6 USMAP schemas verified in `bin/acr_stage.usmap`:
//! - `AISplineData`: `ID (FName)`, `BaseSplineData (InterpolatingSplineData)`, `Payloads (Array<AISplinePayloadData>)`
//! - `InterpolatingSplineData`: `Points (Array<SplinePointData>)`, `GridElementsData (Array<GridElementHeightData>)`, `GridData (GridData)`
//! - `AISplinePayloadData`: `ForwardVector`, `Direction`, `Length`, `Grade`, `Compression`, `Radius`,
//!   `DistFromCorner`, `DistFromNextCorner`, `Sides[2]`, `Boundaries[2]`, `CornerSection`
//! - `SplineDataIndicesSet`: `Values (TSet<i32>)`

use anyhow::{Result, bail};
use glam::DVec3;
use ue_asset::properties::UnversionedHeader;
use wrcg_formats::route::RoutePoint;

use super::io::{
    is_zero_vec3, read_f32, read_f64, read_fname, read_i8, read_i32, read_u32, read_u32_vec,
    read_vec3_f64, write_fname, write_vec3_f64,
};

/// Single sampled centerline point in `InterpolatingSplineData.Points`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplinePointData {
    /// Sample position in UE Z-up cm (or DM frame matching stage spline convention).
    pub point: [f64; 3],
    /// Cumulative arc length from spline start (cm).
    pub point_length: f64,
}

impl SplinePointData {
    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut point = [0.0; 3];
        let mut point_length = 0.0;
        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => point = read_vec3_f64(data, pos)?,
                1 => point_length = read_f64(data, pos)?,
                other => bail!("Unexpected SplinePointData slot {other} at offset {}", *pos),
            }
        }
        Ok(Self {
            point,
            point_length,
        })
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        let slots = [(0, is_zero_vec3(self.point)), (1, self.point_length == 0.0)];
        UnversionedHeader::from_slots(&slots).write(out);
        if !slots[0].1 {
            write_vec3_f64(self.point, out);
        }
        if !slots[1].1 {
            out.extend_from_slice(&self.point_length.to_le_bytes());
        }
    }
}

/// Spatial lookup cell storing closest spline sample indices (`GridElementData`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GridElementData {
    pub closest_indices: Vec<u32>,
}

impl GridElementData {
    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut closest_indices = Vec::new();
        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => {
                    let count = read_u32(data, pos)? as usize;
                    closest_indices = read_u32_vec(data, pos, count)?;
                }
                other => bail!("Unexpected GridElementData slot {other} at offset {}", *pos),
            }
        }
        Ok(Self { closest_indices })
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        UnversionedHeader::from_slots(&[(0, false)]).write(out);
        out.extend_from_slice(&(self.closest_indices.len() as u32).to_le_bytes());
        for &idx in &self.closest_indices {
            out.extend_from_slice(&idx.to_le_bytes());
        }
    }
}

/// Height-layered spatial lookup entry (`GridElementHeightData`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GridElementHeightData {
    pub grid_elements_height_data: Vec<GridElementData>,
}

impl GridElementHeightData {
    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut grid_elements_height_data = Vec::new();
        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => {
                    let count = read_u32(data, pos)? as usize;
                    grid_elements_height_data = Vec::with_capacity(count);
                    for _ in 0..count {
                        grid_elements_height_data.push(GridElementData::parse(data, pos)?);
                    }
                }
                other => bail!(
                    "Unexpected GridElementHeightData slot {other} at offset {}",
                    *pos
                ),
            }
        }
        Ok(Self {
            grid_elements_height_data,
        })
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        UnversionedHeader::from_slots(&[(0, false)]).write(out);
        out.extend_from_slice(&(self.grid_elements_height_data.len() as u32).to_le_bytes());
        for elem in &self.grid_elements_height_data {
            elem.write_to(out);
        }
    }
}

/// Spatial lookup grid bounds and sampling parameters (`GridData`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridData {
    pub max_extreme: [f64; 3],
    pub min_extreme: [f64; 3],
    pub sampling_density: f32,
    pub neighbors_considered_number: u32,
}

impl Default for GridData {
    fn default() -> Self {
        Self {
            max_extreme: [0.0; 3],
            min_extreme: [0.0; 3],
            sampling_density: 100.0,
            neighbors_considered_number: 4,
        }
    }
}

impl GridData {
    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut out = Self {
            max_extreme: [0.0; 3],
            min_extreme: [0.0; 3],
            sampling_density: 0.0,
            neighbors_considered_number: 0,
        };
        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => out.max_extreme = read_vec3_f64(data, pos)?,
                1 => out.min_extreme = read_vec3_f64(data, pos)?,
                2 => out.sampling_density = read_f32(data, pos)?,
                3 => out.neighbors_considered_number = read_u32(data, pos)?,
                other => bail!("Unexpected GridData slot {other} at offset {}", *pos),
            }
        }
        Ok(out)
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        let slots = [
            (0, is_zero_vec3(self.max_extreme)),
            (1, is_zero_vec3(self.min_extreme)),
            (2, self.sampling_density == 0.0),
            (3, self.neighbors_considered_number == 0),
        ];
        UnversionedHeader::from_slots(&slots).write(out);
        if !slots[0].1 {
            write_vec3_f64(self.max_extreme, out);
        }
        if !slots[1].1 {
            write_vec3_f64(self.min_extreme, out);
        }
        if !slots[2].1 {
            out.extend_from_slice(&self.sampling_density.to_le_bytes());
        }
        if !slots[3].1 {
            out.extend_from_slice(&self.neighbors_considered_number.to_le_bytes());
        }
    }
}

/// Core spline polyline and acceleration grid (`InterpolatingSplineData`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InterpolatingSplineData {
    pub points: Vec<SplinePointData>,
    pub grid_elements_data: Vec<GridElementHeightData>,
    pub grid_data: GridData,
}

impl InterpolatingSplineData {
    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut out = Self::default();
        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => {
                    let count = read_u32(data, pos)? as usize;
                    out.points = Vec::with_capacity(count);
                    for _ in 0..count {
                        out.points.push(SplinePointData::parse(data, pos)?);
                    }
                }
                1 => {
                    let count = read_u32(data, pos)? as usize;
                    out.grid_elements_data = Vec::with_capacity(count);
                    for _ in 0..count {
                        out.grid_elements_data
                            .push(GridElementHeightData::parse(data, pos)?);
                    }
                }
                2 => out.grid_data = GridData::parse(data, pos)?,
                other => bail!(
                    "Unexpected InterpolatingSplineData slot {other} at offset {}",
                    *pos
                ),
            }
        }
        Ok(out)
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        UnversionedHeader::from_slots(&[(0, false), (1, false), (2, false)]).write(out);
        out.extend_from_slice(&(self.points.len() as u32).to_le_bytes());
        for pt in &self.points {
            pt.write_to(out);
        }
        out.extend_from_slice(&(self.grid_elements_data.len() as u32).to_le_bytes());
        for ge in &self.grid_elements_data {
            ge.write_to(out);
        }
        self.grid_data.write_to(out);
    }
}

/// Per-sample driving & geometry payload (`AISplinePayloadData`, 13 USMAP slots).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiSplinePayloadData {
    /// Unit tangent forward vector along the centerline.
    pub forward_vector: [f64; 3],
    /// Lateral banking / heading angle (radians).
    pub direction: f32,
    /// Cumulative spline distance (cm).
    pub length: f32,
    /// Longitudinal grade (`dz / ds`).
    pub grade: f32,
    /// Vertical compression / crest curvature (`d²z / ds²`).
    pub compression: f32,
    /// Signed horizontal turn radius (cm; large finite value on straights).
    pub radius: f32,
    pub dist_from_corner: f32,
    pub dist_from_next_corner: f32,
    /// Left and right driveable road half-widths (cm).
    pub sides: [f32; 2],
    /// Left and right outer clearance boundary widths (cm).
    pub boundaries: [f32; 2],
    /// Corner classification bucket (`-1` = left, `0` = straight, `1` = right).
    pub corner_section: i8,
}

impl Default for AiSplinePayloadData {
    fn default() -> Self {
        Self {
            forward_vector: [1.0, 0.0, 0.0],
            direction: 0.0,
            length: 0.0,
            grade: 0.0,
            compression: 0.0,
            radius: 100_000.0,
            dist_from_corner: 0.0,
            dist_from_next_corner: 0.0,
            sides: [350.0, 350.0],
            boundaries: [550.0, 550.0],
            corner_section: 0,
        }
    }
}

impl AiSplinePayloadData {
    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut out = Self {
            forward_vector: [0.0; 3],
            direction: 0.0,
            length: 0.0,
            grade: 0.0,
            compression: 0.0,
            radius: 0.0,
            dist_from_corner: 0.0,
            dist_from_next_corner: 0.0,
            sides: [0.0; 2],
            boundaries: [0.0; 2],
            corner_section: 0,
        };
        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => out.forward_vector = read_vec3_f64(data, pos)?,
                1 => out.direction = read_f32(data, pos)?,
                2 => out.length = read_f32(data, pos)?,
                3 => out.grade = read_f32(data, pos)?,
                4 => out.compression = read_f32(data, pos)?,
                5 => out.radius = read_f32(data, pos)?,
                6 => out.dist_from_corner = read_f32(data, pos)?,
                7 => out.dist_from_next_corner = read_f32(data, pos)?,
                8 => out.sides[0] = read_f32(data, pos)?,
                9 => out.sides[1] = read_f32(data, pos)?,
                10 => out.boundaries[0] = read_f32(data, pos)?,
                11 => out.boundaries[1] = read_f32(data, pos)?,
                12 => out.corner_section = read_i8(data, pos)?,
                other => bail!(
                    "Unexpected AISplinePayloadData slot {other} at offset {}",
                    *pos
                ),
            }
        }
        Ok(out)
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        let slots = [
            (0, is_zero_vec3(self.forward_vector)),
            (1, self.direction == 0.0),
            (2, self.length == 0.0),
            (3, self.grade == 0.0),
            (4, self.compression == 0.0),
            (5, self.radius == 0.0),
            (6, self.dist_from_corner == 0.0),
            (7, self.dist_from_next_corner == 0.0),
            (8, self.sides[0] == 0.0),
            (9, self.sides[1] == 0.0),
            (10, self.boundaries[0] == 0.0),
            (11, self.boundaries[1] == 0.0),
            (12, self.corner_section == 0),
        ];
        UnversionedHeader::from_slots(&slots).write(out);
        if !slots[0].1 {
            write_vec3_f64(self.forward_vector, out);
        }
        if !slots[1].1 {
            out.extend_from_slice(&self.direction.to_le_bytes());
        }
        if !slots[2].1 {
            out.extend_from_slice(&self.length.to_le_bytes());
        }
        if !slots[3].1 {
            out.extend_from_slice(&self.grade.to_le_bytes());
        }
        if !slots[4].1 {
            out.extend_from_slice(&self.compression.to_le_bytes());
        }
        if !slots[5].1 {
            out.extend_from_slice(&self.radius.to_le_bytes());
        }
        if !slots[6].1 {
            out.extend_from_slice(&self.dist_from_corner.to_le_bytes());
        }
        if !slots[7].1 {
            out.extend_from_slice(&self.dist_from_next_corner.to_le_bytes());
        }
        if !slots[8].1 {
            out.extend_from_slice(&self.sides[0].to_le_bytes());
        }
        if !slots[9].1 {
            out.extend_from_slice(&self.sides[1].to_le_bytes());
        }
        if !slots[10].1 {
            out.extend_from_slice(&self.boundaries[0].to_le_bytes());
        }
        if !slots[11].1 {
            out.extend_from_slice(&self.boundaries[1].to_le_bytes());
        }
        if !slots[12].1 {
            out.push(self.corner_section as u8);
        }
    }
}

/// Complete `AISplineData` entry in `BakedDataContainer.BakedSplinesData` (USMAP slot 4).
#[derive(Debug, Clone, PartialEq)]
pub struct AiSplineData {
    /// Spline identifier `FName` `(name_index, number)` (e.g. `CenterSpline`, `IdealSpline`).
    pub id: (i32, i32),
    pub base_spline_data: InterpolatingSplineData,
    pub payloads: Vec<AiSplinePayloadData>,
}

/// Configuration for synthesizing an `AiSplineData` from a WRCG route polyline.
#[derive(Debug, Clone, Copy)]
pub struct SplineBuildSpec {
    /// Road half-width on `[left, right]` in meters.
    pub half_widths_m: [f32; 2],
    /// Outer clearance boundary half-width on `[left, right]` in meters.
    pub boundary_widths_m: [f32; 2],
    /// Curvature threshold (`1 / radius_m`) above which a sample counts as a corner.
    pub corner_curvature_thresh: f64,
    /// Reverse travel direction (for Reverse stage `DataLayer` variants).
    pub reverse: bool,
}

impl Default for SplineBuildSpec {
    fn default() -> Self {
        Self {
            half_widths_m: [3.5, 3.5],
            boundary_widths_m: [5.5, 5.5],
            corner_curvature_thresh: 0.008, // R < 125 m
            reverse: false,
        }
    }
}

impl AiSplineData {
    /// Synthesize a complete `AiSplineData` (sampled UE Z-up cm centerline points, bounds,
    /// forward vectors, grade, curvature radius, banking/compression, corner distances, and road
    /// widths) from a WRCG meter route polyline and stage origin shift.
    pub fn from_route(
        id: (i32, i32),
        route: &[RoutePoint],
        shift_m: [f32; 3],
        spec: SplineBuildSpec,
    ) -> Self {
        if route.is_empty() {
            return Self {
                id,
                base_spline_data: InterpolatingSplineData::default(),
                payloads: Vec::new(),
            };
        }

        // Convert WRCG Z-up meters -> UE5 Z-up cm (Y negated), reversing order if requested.
        let ordered: Vec<DVec3> = if spec.reverse {
            route
                .iter()
                .rev()
                .map(|p| wrcg_m_to_ue_cm(p.pos, shift_m))
                .collect()
        } else {
            route
                .iter()
                .map(|p| wrcg_m_to_ue_cm(p.pos, shift_m))
                .collect()
        };

        let n = ordered.len();
        let mut cum_len = vec![0.0f64; n];
        let mut min_ext = [f64::INFINITY; 3];
        let mut max_ext = [f64::NEG_INFINITY; 3];

        for i in 0..n {
            let p = ordered[i];
            if i > 0 {
                cum_len[i] = cum_len[i - 1] + ordered[i - 1].distance(p);
            }
            let arr = p.to_array();
            for a in 0..3 {
                min_ext[a] = min_ext[a].min(arr[a]);
                max_ext[a] = max_ext[a].max(arr[a]);
            }
        }

        let points: Vec<SplinePointData> = ordered
            .iter()
            .zip(cum_len.iter())
            .map(|(p, &len)| SplinePointData {
                point: p.to_array(),
                point_length: len,
            })
            .collect();

        let payloads = compute_spline_payloads(&ordered, &cum_len, spec);

        Self {
            id,
            base_spline_data: InterpolatingSplineData {
                points,
                grid_elements_data: Vec::new(),
                grid_data: GridData {
                    max_extreme: max_ext,
                    min_extreme: min_ext,
                    sampling_density: 100.0,
                    neighbors_considered_number: 4,
                },
            },
            payloads,
        }
    }

    pub fn sample_count(&self) -> usize {
        self.base_spline_data.points.len()
    }

    pub fn total_length_cm(&self) -> f64 {
        self.base_spline_data
            .points
            .last()
            .map_or(0.0, |p| p.point_length)
    }

    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut id = (0, 0);
        let mut base_spline_data = InterpolatingSplineData::default();
        let mut payloads = Vec::new();
        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => id = read_fname(data, pos)?,
                1 => base_spline_data = InterpolatingSplineData::parse(data, pos)?,
                2 => {
                    let count = read_u32(data, pos)? as usize;
                    payloads = Vec::with_capacity(count);
                    for _ in 0..count {
                        payloads.push(AiSplinePayloadData::parse(data, pos)?);
                    }
                }
                other => bail!("Unexpected AISplineData slot {other} at offset {}", *pos),
            }
        }
        Ok(Self {
            id,
            base_spline_data,
            payloads,
        })
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        UnversionedHeader::from_slots(&[(0, self.id == (0, 0)), (1, false), (2, false)]).write(out);
        if self.id != (0, 0) {
            write_fname(self.id, out);
        }
        self.base_spline_data.write_to(out);
        out.extend_from_slice(&(self.payloads.len() as u32).to_le_bytes());
        for p in &self.payloads {
            p.write_to(out);
        }
    }
}

/// Entry in `BakedDataContainer.DataLayerToSplineDataIndices` (`Map<FName, SplineDataIndicesSet>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataLayerSplineIndicesEntry {
    pub layer_name: (i32, i32),
    pub spline_indices: Vec<i32>,
}

impl DataLayerSplineIndicesEntry {
    pub(crate) fn parse_map(data: &[u8], pos: &mut usize) -> Result<Vec<Self>> {
        let _num_keys_to_remove = read_i32(data, pos)?;
        let map_count = read_i32(data, pos)?;
        if map_count < 0 {
            bail!("Negative DataLayerToSplineDataIndices map count: {map_count}");
        }
        let mut entries = Vec::with_capacity(map_count as usize);
        for _ in 0..map_count {
            let layer_name = read_fname(data, pos)?;
            let set_hdr = UnversionedHeader::read(data, pos)?;
            let mut spline_indices = Vec::new();
            for (slot, is_zero) in set_hdr.slots() {
                if is_zero {
                    continue;
                }
                if slot == 0 {
                    let _num_remove = read_i32(data, pos)?;
                    let set_count = read_i32(data, pos)?;
                    if set_count < 0 {
                        bail!("Negative SplineDataIndicesSet count: {set_count}");
                    }
                    spline_indices = Vec::with_capacity(set_count as usize);
                    for _ in 0..set_count {
                        spline_indices.push(read_i32(data, pos)?);
                    }
                } else {
                    bail!("Unexpected SplineDataIndicesSet slot {slot}");
                }
            }
            entries.push(Self {
                layer_name,
                spline_indices,
            });
        }
        Ok(entries)
    }

    pub(crate) fn write_map(entries: &[Self], out: &mut Vec<u8>) {
        out.extend_from_slice(&0i32.to_le_bytes()); // NumKeysToRemove = 0
        out.extend_from_slice(&(entries.len() as i32).to_le_bytes());
        for entry in entries {
            write_fname(entry.layer_name, out);
            UnversionedHeader::from_slots(&[(0, false)]).write(out);
            out.extend_from_slice(&0i32.to_le_bytes()); // TSet NumElementsToRemove = 0
            out.extend_from_slice(&(entry.spline_indices.len() as i32).to_le_bytes());
            for &idx in &entry.spline_indices {
                out.extend_from_slice(&idx.to_le_bytes());
            }
        }
    }
}

fn compute_spline_payloads(
    ordered: &[DVec3],
    cum_len: &[f64],
    spec: SplineBuildSpec,
) -> Vec<AiSplinePayloadData> {
    let n = ordered.len();
    let mut payloads = Vec::with_capacity(n);
    let mut is_corner = vec![false; n];
    let sides_cm = [spec.half_widths_m[0] * 100.0, spec.half_widths_m[1] * 100.0];
    let bounds_cm = [
        spec.boundary_widths_m[0] * 100.0,
        spec.boundary_widths_m[1] * 100.0,
    ];

    for i in 0..n {
        let prev = ordered[i.saturating_sub(1)];
        let curr = ordered[i];
        let next = ordered[(i + 1).min(n - 1)];
        let tangent = (next - prev).normalize_or(DVec3::X);
        let ds_m = ((cum_len[(i + 1).min(n - 1)] - cum_len[i.saturating_sub(1)]) / 100.0).max(1e-3);

        let kappa_per_m = if i > 0 && i + 1 < n {
            let v1 = (curr - prev).truncate().normalize_or(glam::DVec2::X);
            let v2 = (next - curr).truncate().normalize_or(v1);
            let cross_z = v1.x * v2.y - v1.y * v2.x;
            let dot = v1.dot(v2).clamp(-1.0, 1.0);
            cross_z.atan2(dot) / (ds_m * 0.5).max(1e-3)
        } else {
            0.0
        };

        let radius_cm = if kappa_per_m.abs() > 1e-5 {
            (100.0 / kappa_per_m).clamp(-1_000_000.0, 1_000_000.0) as f32
        } else {
            1_000_000.0
        };
        let corner_section = if kappa_per_m.abs() >= spec.corner_curvature_thresh {
            is_corner[i] = true;
            if kappa_per_m > 0.0 { 1 } else { -1 }
        } else {
            0
        };

        let grade = ((next.z - prev.z) / (ds_m * 100.0)) as f32;
        let z_prev = if i > 0 {
            (curr.z - prev.z) / curr.distance(prev).max(1.0)
        } else {
            0.0
        };
        let z_next = if i + 1 < n {
            (next.z - curr.z) / next.distance(curr).max(1.0)
        } else {
            0.0
        };
        let compression = ((z_next - z_prev) / (ds_m * 0.5).max(1.0)) as f32;
        let banking_rad = (kappa_per_m * 2.5).clamp(-0.14, 0.14) as f32;

        payloads.push(AiSplinePayloadData {
            forward_vector: tangent.to_array(),
            direction: banking_rad,
            length: cum_len[i] as f32,
            grade,
            compression,
            radius: radius_cm,
            dist_from_corner: 0.0,
            dist_from_next_corner: 0.0,
            sides: sides_cm,
            boundaries: bounds_cm,
            corner_section,
        });
    }

    let mut last_corner_len: Option<f64> = None;
    for i in 0..n {
        if is_corner[i] {
            last_corner_len = Some(cum_len[i]);
        } else if let Some(c_len) = last_corner_len {
            payloads[i].dist_from_corner = (cum_len[i] - c_len) as f32;
        }
    }
    let mut next_corner_len: Option<f64> = None;
    for i in (0..n).rev() {
        if is_corner[i] {
            next_corner_len = Some(cum_len[i]);
        } else if let Some(c_len) = next_corner_len {
            payloads[i].dist_from_next_corner = (c_len - cum_len[i]) as f32;
        }
    }
    payloads
}

#[inline]
fn wrcg_m_to_ue_cm(p: DVec3, shift_m: [f32; 3]) -> DVec3 {
    DVec3::new(
        (p.x - f64::from(shift_m[0])) * 100.0,
        -(p.y - f64::from(shift_m[1])) * 100.0,
        (p.z - f64::from(shift_m[2])) * 100.0,
    )
}
