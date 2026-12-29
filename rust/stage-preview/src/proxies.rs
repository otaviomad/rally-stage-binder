//! Stylized procedural proxy geometry for external stock ACR foliage HISMs
//! (e.g. `/Game/Foliage/Trees/AleppoPine/SM_AleppoPine01`, `SM_Oak01`, `SM_Boxthorn01`,
//! `SM_Greengrass_Extended_long_01`) whose meshes live in stock game `.ucas` archives rather
//! than the mod's local `legacy/` folder.
//!
//! Every triangle follows UE 5.6 left-handed outward winding (`(p2 - p0).cross(p1 - p0)` points
//! along the outward normal, projecting CCW on screen under `FrontFace::Ccw`).

use crate::camera::Aabb;
use crate::scene::{InstanceMatrix, MeshVertex, SceneMesh, SceneSection};
use glam::Vec3;
use std::f32::consts::TAU;

/// Maximum grass-tuft HISM instances kept per component (evenly strided when exceeded).
const MAX_GRASS_PROXY_INSTANCES: usize = 20_000;

/// Archetype of a stock ACR foliage mesh inferred from its UE package/object name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FoliageProxyKind {
    Conifer,
    Broadleaf,
    Shrub,
    Grass,
}

impl FoliageProxyKind {
    /// Classify a UE package path as a stock foliage proxy, or `None` for non-foliage meshes.
    pub fn classify(ue_package_path: &str) -> Option<Self> {
        let low = ue_package_path.to_ascii_lowercase();
        let is_foliage_path = low.contains("/foliage/")
            || low.contains("/vegetation/")
            || low.contains("/trees/")
            || low.contains("/groundcover/");

        if low.contains("grass")
            || low.contains("groundcover")
            || low.contains("weed")
            || low.contains("clover")
        {
            return Some(Self::Grass);
        }
        if low.contains("pine")
            || low.contains("spruce")
            || low.contains("fir")
            || low.contains("cypress")
            || low.contains("cedar")
            || low.contains("conifer")
        {
            return Some(Self::Conifer);
        }
        if low.contains("boxthorn")
            || low.contains("shrub")
            || low.contains("bush")
            || low.contains("fern")
            || low.contains("hedge")
            || low.contains("bramble")
            || low.contains("gorse")
        {
            return Some(Self::Shrub);
        }
        if low.contains("oak")
            || low.contains("birch")
            || low.contains("smoketree")
            || low.contains("beech")
            || low.contains("maple")
            || low.contains("poplar")
            || low.contains("olive")
            || low.contains("willow")
            || low.contains("tree")
            || is_foliage_path
        {
            return Some(Self::Broadleaf);
        }
        None
    }

    pub const fn mesh_name(self) -> &'static str {
        match self {
            Self::Conifer => "Proxy_ConiferTree",
            Self::Broadleaf => "Proxy_BroadleafTree",
            Self::Shrub => "Proxy_Shrub",
            Self::Grass => "Proxy_GrassTuft",
        }
    }

    /// Evenly thin huge ground-cover grass HISM arrays while preserving 100% of trees & shrubs.
    pub fn filter_instances(self, matrices: Vec<InstanceMatrix>) -> Vec<InstanceMatrix> {
        if self != Self::Grass || matrices.len() <= MAX_GRASS_PROXY_INSTANCES {
            return matrices;
        }
        let stride = matrices.len().div_ceil(MAX_GRASS_PROXY_INSTANCES);
        matrices.into_iter().step_by(stride).collect()
    }

    /// Build a lightweight UE 5.6-wound [`SceneMesh`] for this foliage archetype (units in UE cm).
    pub fn build_mesh(self) -> SceneMesh {
        match self {
            Self::Conifer => build_conifer_proxy(),
            Self::Broadleaf => build_broadleaf_proxy(),
            Self::Shrub => build_shrub_proxy(),
            Self::Grass => build_grass_proxy(),
        }
    }
}

struct ProxyMeshBuilder {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    sections: Vec<SceneSection>,
    bounds: Aabb,
}

impl ProxyMeshBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            sections: Vec::new(),
            bounds: Aabb::EMPTY,
        }
    }

    fn push_vertex(&mut self, pos: Vec3, normal: Vec3, uv: [f32; 2]) -> u32 {
        let n = normal.normalize_or(Vec3::Z);
        let ref_axis = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let t = ref_axis.cross(n).normalize_or(Vec3::X);
        self.bounds.include_point(pos);
        let idx = self.vertices.len() as u32;
        self.vertices.push([
            pos.x, pos.y, pos.z, n.x, n.y, n.z, t.x, t.y, t.z, 1.0, uv[0], uv[1], 0.0, 0.0, 0.0,
            1.0,
        ]);
        idx
    }

    /// Push a triangle oriented so its UE 5.6 LH outward normal `(p2 - p0) x (p1 - p0)` aligns
    /// with `desired_outward`.
    fn push_oriented_tri(&mut self, i0: u32, i1: u32, i2: u32, desired_outward: Vec3) {
        let p0 = Vec3::new(
            self.vertices[i0 as usize][0],
            self.vertices[i0 as usize][1],
            self.vertices[i0 as usize][2],
        );
        let p1 = Vec3::new(
            self.vertices[i1 as usize][0],
            self.vertices[i1 as usize][1],
            self.vertices[i1 as usize][2],
        );
        let p2 = Vec3::new(
            self.vertices[i2 as usize][0],
            self.vertices[i2 as usize][1],
            self.vertices[i2 as usize][2],
        );
        // UE 5.6 outward normal is (p2 - p0) x (p1 - p0).
        let ue_out = (p2 - p0).cross(p1 - p0);
        if ue_out.dot(desired_outward) >= 0.0 {
            self.indices.extend_from_slice(&[i0, i1, i2]);
        } else {
            self.indices.extend_from_slice(&[i0, i2, i1]);
        }
    }

    /// Add a frustum/cone around the Z axis from `z0` (radius `r0`) to `z1` (radius `r1`).
    fn add_frustum(&mut self, z0: f32, r0: f32, z1: f32, r1: f32, sides: usize) {
        let slope = (r0 - r1) / (z1 - z0).max(1.0);
        for s in 0..sides {
            let a0 = (s as f32 / sides as f32) * TAU;
            let a1 = ((s + 1) as f32 / sides as f32) * TAU;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();

            let p00 = Vec3::new(c0 * r0, s0 * r0, z0);
            let p10 = Vec3::new(c1 * r0, s1 * r0, z0);
            let p01 = Vec3::new(c0 * r1, s0 * r1, z1);
            let p11 = Vec3::new(c1 * r1, s1 * r1, z1);

            let n0 = Vec3::new(c0, s0, slope).normalize_or(Vec3::Z);
            let n1 = Vec3::new(c1, s1, slope).normalize_or(Vec3::Z);
            let out_mid = (n0 + n1).normalize_or(Vec3::Z);

            let u0 = s as f32 / sides as f32;
            let u1 = (s + 1) as f32 / sides as f32;

            let v00 = self.push_vertex(p00, n0, [u0, 1.0]);
            let v10 = self.push_vertex(p10, n1, [u1, 1.0]);
            if r1 > 1.0 {
                let v01 = self.push_vertex(p01, n0, [u0, 0.0]);
                let v11 = self.push_vertex(p11, n1, [u1, 0.0]);
                self.push_oriented_tri(v00, v10, v11, out_mid);
                self.push_oriented_tri(v00, v11, v01, out_mid);
            } else {
                let tip = self.push_vertex(
                    Vec3::new(0.0, 0.0, z1),
                    out_mid,
                    [f32::midpoint(u0, u1), 0.0],
                );
                self.push_oriented_tri(v00, v10, tip, out_mid);
            }
        }
    }

    /// Add a bottom disk cap facing `-Z` so underside isn't open when viewed from below.
    fn add_disk_cap(&mut self, z: f32, r: f32, sides: usize, normal_z: f32) {
        let n = Vec3::new(0.0, 0.0, normal_z);
        let center = self.push_vertex(Vec3::new(0.0, 0.0, z), n, [0.5, 0.5]);
        let mut ring = Vec::with_capacity(sides);
        for s in 0..sides {
            let a = (s as f32 / sides as f32) * TAU;
            let (sa, ca) = a.sin_cos();
            ring.push(self.push_vertex(
                Vec3::new(ca * r, sa * r, z),
                n,
                [0.5 + 0.5 * ca, 0.5 + 0.5 * sa],
            ));
        }
        for s in 0..sides {
            let next = (s + 1) % sides;
            self.push_oriented_tri(center, ring[s], ring[next], n);
        }
    }

    /// Add a faceted canopy ellipsoid centered at `center` with radii `(rx, ry, rz)`.
    fn add_crown_sphere(&mut self, center: Vec3, radius_xy: f32, radius_z: f32, sides: usize) {
        let rings: [(f32, f32); 5] = [
            (-1.0, 0.0),
            (-0.45, 0.88),
            (0.08, 1.0),
            (0.62, 0.72),
            (1.0, 0.0),
        ];
        for r_idx in 0..rings.len() - 1 {
            let (z0_f, rad0_f) = rings[r_idx];
            let (z1_f, rad1_f) = rings[r_idx + 1];
            let z0 = center.z + z0_f * radius_z;
            let z1 = center.z + z1_f * radius_z;
            let r0 = rad0_f * radius_xy;
            let r1 = rad1_f * radius_xy;

            for s in 0..sides {
                let a0 = (s as f32 / sides as f32) * TAU;
                let a1 = ((s + 1) as f32 / sides as f32) * TAU;
                let (s0, c0) = a0.sin_cos();
                let (s1, c1) = a1.sin_cos();

                let p00 = Vec3::new(center.x + c0 * r0, center.y + s0 * r0, z0);
                let p10 = Vec3::new(center.x + c1 * r0, center.y + s1 * r0, z0);
                let p01 = Vec3::new(center.x + c0 * r1, center.y + s0 * r1, z1);
                let p11 = Vec3::new(center.x + c1 * r1, center.y + s1 * r1, z1);

                let n00 = (p00 - center).normalize_or(Vec3::Z);
                let n10 = (p10 - center).normalize_or(Vec3::Z);
                let n01 = (p01 - center).normalize_or(Vec3::Z);
                let n11 = (p11 - center).normalize_or(Vec3::Z);
                let out_mid = (n00 + n10 + n01 + n11).normalize_or(Vec3::Z);

                if r0 < 1.0 {
                    let bot = self.push_vertex(p00, n00, [0.5, 1.0]);
                    let v01 = self.push_vertex(p01, n01, [0.0, 0.5]);
                    let v11 = self.push_vertex(p11, n11, [1.0, 0.5]);
                    self.push_oriented_tri(bot, v11, v01, out_mid);
                } else if r1 < 1.0 {
                    let v00 = self.push_vertex(p00, n00, [0.0, 0.5]);
                    let v10 = self.push_vertex(p10, n10, [1.0, 0.5]);
                    let top = self.push_vertex(p01, n01, [0.5, 0.0]);
                    self.push_oriented_tri(v00, v10, top, out_mid);
                } else {
                    let v00 = self.push_vertex(p00, n00, [0.0, 1.0]);
                    let v10 = self.push_vertex(p10, n10, [1.0, 1.0]);
                    let v01 = self.push_vertex(p01, n01, [0.0, 0.0]);
                    let v11 = self.push_vertex(p11, n11, [1.0, 0.0]);
                    self.push_oriented_tri(v00, v10, v11, out_mid);
                    self.push_oriented_tri(v00, v11, v01, out_mid);
                }
            }
        }
    }

    fn finish_section(&mut self, first_index: u32, material_key: &str) {
        let index_count = (self.indices.len() as u32).saturating_sub(first_index);
        if index_count > 0 {
            self.sections.push(SceneSection {
                first_index,
                index_count,
                default_material_key: material_key.to_string(),
            });
        }
    }

    fn build(self, name: &str) -> SceneMesh {
        SceneMesh {
            name: name.to_string(),
            vertices: self.vertices,
            indices: self.indices,
            sections: self.sections,
            local_bounds: self.bounds,
            has_verge_feather: false,
        }
    }
}

fn build_conifer_proxy() -> SceneMesh {
    // Tall 10.5 m spruce/pine silhouette (clearly distinct from 1-2 m ground shrubs).
    let mut b = ProxyMeshBuilder::new();
    let s0 = b.indices.len() as u32;
    b.add_frustum(0.0, 26.0, 420.0, 12.0, 6);
    b.finish_section(s0, "proxy:bark");

    let s1 = b.indices.len() as u32;
    b.add_frustum(230.0, 235.0, 600.0, 48.0, 7);
    b.add_disk_cap(230.0, 235.0, 7, -1.0);
    b.add_frustum(470.0, 190.0, 820.0, 32.0, 7);
    b.add_disk_cap(470.0, 190.0, 7, -1.0);
    b.add_frustum(700.0, 130.0, 1050.0, 0.0, 7);
    b.add_disk_cap(700.0, 130.0, 7, -1.0);
    b.finish_section(s1, "proxy:conifer_leaf");

    b.build(FoliageProxyKind::Conifer.mesh_name())
}

fn build_broadleaf_proxy() -> SceneMesh {
    // Tall 9.0 m broadleaf oak/beech silhouette with clear trunk & multi-lobe canopy.
    let mut b = ProxyMeshBuilder::new();
    let s0 = b.indices.len() as u32;
    b.add_frustum(0.0, 32.0, 390.0, 18.0, 6);
    b.finish_section(s0, "proxy:bark");

    let s1 = b.indices.len() as u32;
    b.add_crown_sphere(Vec3::new(0.0, 0.0, 625.0), 300.0, 270.0, 7);
    b.add_crown_sphere(Vec3::new(150.0, -90.0, 520.0), 185.0, 165.0, 6);
    b.add_crown_sphere(Vec3::new(-135.0, 110.0, 550.0), 195.0, 175.0, 6);
    b.finish_section(s1, "proxy:broadleaf_leaf");

    b.build(FoliageProxyKind::Broadleaf.mesh_name())
}

fn build_shrub_proxy() -> SceneMesh {
    // Low 1.55 m roadside bush/boxthorn (clearly distinct from 9-10.5 m canopy trees).
    let mut b = ProxyMeshBuilder::new();
    let s0 = b.indices.len() as u32;
    b.add_crown_sphere(Vec3::new(0.0, 0.0, 78.0), 115.0, 77.0, 6);
    b.add_crown_sphere(Vec3::new(58.0, 42.0, 58.0), 74.0, 56.0, 5);
    b.finish_section(s0, "proxy:shrub_leaf");
    b.build(FoliageProxyKind::Shrub.mesh_name())
}

fn build_grass_proxy() -> SceneMesh {
    // 5 slender tapered grass blades arranged in a natural radial tuft (5 triangles total),
    // avoiding boxy opaque billboard cards while keeping zero alpha-overdraw cost.
    let mut b = ProxyMeshBuilder::new();
    let s0 = b.indices.len() as u32;
    let blades: [(f32, f32, f32, f32, f32); 5] = [
        (0.0, 6.0, 26.0, 8.0, 0.0),
        (1.26, 5.5, 31.0, 11.0, 4.0),
        (2.51, 5.0, 23.0, 9.0, 3.0),
        (3.77, 5.5, 29.0, 10.0, 4.0),
        (5.03, 5.0, 25.0, 8.5, 3.5),
    ];
    for (angle, half_w, height, lean, offset_r) in blades {
        let (sa, ca) = angle.sin_cos();
        let radial = Vec3::new(ca, sa, 0.0);
        let tangent = Vec3::new(-sa, ca, 0.0);
        let base_c = radial * offset_r;
        let p0 = base_c - tangent * half_w;
        let p1 = base_c + tangent * half_w;
        let tip = base_c + radial * lean + Vec3::new(0.0, 0.0, height);
        let n_base = (radial * 0.25 + Vec3::Z).normalize();
        let n_tip = (radial * 0.35 + Vec3::Z).normalize();
        let v0 = b.push_vertex(p0, n_base, [0.0, 1.0]);
        let v1 = b.push_vertex(p1, n_base, [1.0, 1.0]);
        let v2 = b.push_vertex(tip, n_tip, [0.5, 0.0]);
        b.push_oriented_tri(v0, v1, v2, n_base);
    }
    b.finish_section(s0, "proxy:grass_blade");
    b.build(FoliageProxyKind::Grass.mesh_name())
}

/// Build an upright 1.75 m stylized rally spectator proxy (`BC_CrowdSystemSpawnerBakedActor_C`)
/// following UE 5.6 outward winding (`Proxy_CrowdSpectator`, height `0..175 cm`).
pub fn build_spectator_proxy() -> SceneMesh {
    let mut b = ProxyMeshBuilder::new();
    // Legs / trousers (`0..88 cm`)
    let s0 = b.indices.len() as u32;
    b.add_frustum(0.0, 17.0, 88.0, 15.0, 6);
    b.finish_section(s0, "proxy:spectator_pants");

    // Torso / high-visibility rally jacket (`84..146 cm`)
    let s1 = b.indices.len() as u32;
    b.add_frustum(84.0, 17.0, 146.0, 22.0, 7);
    b.add_disk_cap(146.0, 22.0, 7, 1.0);
    b.finish_section(s1, "proxy:spectator_jacket");

    // Head (`148..175 cm`)
    let s2 = b.indices.len() as u32;
    b.add_crown_sphere(Vec3::new(0.0, 0.0, 161.5), 11.5, 13.5, 6);
    b.finish_section(s2, "proxy:spectator_head");

    b.build("Proxy_CrowdSpectator")
}

/// Build a unit UE 5.6 `DecalComponent` projection quad (`Y in [-1, 1], Z in [-1, 1]` at `X = 0`)
/// whose outward normal points along `-X` (`+Z_world` when the `DecalActor` pitches `-90 deg`).
pub fn build_decal_quad() -> SceneMesh {
    let mut b = ProxyMeshBuilder::new();
    let s0 = b.indices.len() as u32;
    let n = Vec3::NEG_X;
    let v00 = b.push_vertex(Vec3::new(0.0, -1.0, -1.0), n, [0.0, 0.0]);
    let v10 = b.push_vertex(Vec3::new(0.0, 1.0, -1.0), n, [0.0, 1.0]);
    let v11 = b.push_vertex(Vec3::new(0.0, 1.0, 1.0), n, [1.0, 1.0]);
    let v01 = b.push_vertex(Vec3::new(0.0, -1.0, 1.0), n, [1.0, 0.0]);
    b.push_oriented_tri(v00, v10, v11, n);
    b.push_oriented_tri(v00, v11, v01, n);
    b.finish_section(s0, "decal_actor:default");
    b.build("Proxy_DecalQuad")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foliage_classification_matches_stock_acr_paths() {
        assert_eq!(
            FoliageProxyKind::classify("/Game/Foliage/Trees/AleppoPine/SM_AleppoPine01"),
            Some(FoliageProxyKind::Conifer)
        );
        assert_eq!(
            FoliageProxyKind::classify("/Game/Foliage/Trees/Oak/SM_Oak02"),
            Some(FoliageProxyKind::Broadleaf)
        );
        assert_eq!(
            FoliageProxyKind::classify("/Game/Foliage/Trees/Boxthorn/SM_Boxthorn01"),
            Some(FoliageProxyKind::Shrub)
        );
        assert_eq!(
            FoliageProxyKind::classify(
                "/Game/Foliage/GroundCover/GreenGrassLongExtended01/SM_Greengrass_Extended_long_01"
            ),
            Some(FoliageProxyKind::Grass)
        );
        assert_eq!(
            FoliageProxyKind::classify("/Game/Props/RallyProps/Signs/SM_RaceFlyingFinish"),
            None
        );
    }

    #[test]
    fn proxy_meshes_follow_ue5_outward_winding_and_valid_bounds() {
        for (kind, min_z, max_z) in [
            (FoliageProxyKind::Conifer, 900.0f32, 1300.0f32),
            (FoliageProxyKind::Broadleaf, 750.0, 1150.0),
            (FoliageProxyKind::Shrub, 100.0, 210.0),
        ] {
            let mesh = kind.build_mesh();
            assert!(mesh.vertices.len() >= 12);
            assert!(mesh.indices.len() >= 12);
            assert!(mesh.local_bounds.is_valid());
            assert!(
                (min_z..=max_z).contains(&mesh.local_bounds.max.z),
                "{kind:?} height {} cm outside expected [{min_z}, {max_z}] cm",
                mesh.local_bounds.max.z
            );

            // Every triangle's UE5 outward normal `(p2 - p0) x (p1 - p0)` must agree with vertex normals.
            for tri in mesh.indices.as_chunks::<3>().0 {
                let v0 = mesh.vertices[tri[0] as usize];
                let v1 = mesh.vertices[tri[1] as usize];
                let v2 = mesh.vertices[tri[2] as usize];
                let p0 = Vec3::new(v0[0], v0[1], v0[2]);
                let p1 = Vec3::new(v1[0], v1[1], v1[2]);
                let p2 = Vec3::new(v2[0], v2[1], v2[2]);
                let avg_n = Vec3::new(
                    v0[3] + v1[3] + v2[3],
                    v0[4] + v1[4] + v2[4],
                    v0[5] + v1[5] + v2[5],
                );
                let ue_out = (p2 - p0).cross(p1 - p0);
                assert!(
                    ue_out.dot(avg_n) > 0.0,
                    "{kind:?} proxy triangle has inverted UE5 winding"
                );
            }
        }
    }

    #[test]
    fn spectator_and_decal_proxies_match_ue5_dimensions_and_winding() {
        let spec = build_spectator_proxy();
        assert!(spec.local_bounds.is_valid());
        assert!((spec.local_bounds.max.z - 175.0).abs() <= 2.0);
        assert_eq!(spec.sections.len(), 3);
        for tri in spec.indices.as_chunks::<3>().0 {
            let v0 = spec.vertices[tri[0] as usize];
            let v1 = spec.vertices[tri[1] as usize];
            let v2 = spec.vertices[tri[2] as usize];
            let p0 = Vec3::new(v0[0], v0[1], v0[2]);
            let p1 = Vec3::new(v1[0], v1[1], v1[2]);
            let p2 = Vec3::new(v2[0], v2[1], v2[2]);
            let avg_n = Vec3::new(
                v0[3] + v1[3] + v2[3],
                v0[4] + v1[4] + v2[4],
                v0[5] + v1[5] + v2[5],
            );
            assert!((p2 - p0).cross(p1 - p0).dot(avg_n) > 0.0);
        }

        let decal = build_decal_quad();
        assert_eq!(decal.vertices.len(), 4);
        assert_eq!(decal.indices.len(), 6);
        let p0 = Vec3::new(
            decal.vertices[0][0],
            decal.vertices[0][1],
            decal.vertices[0][2],
        );
        let p1 = Vec3::new(
            decal.vertices[decal.indices[1] as usize][0],
            decal.vertices[decal.indices[1] as usize][1],
            decal.vertices[decal.indices[1] as usize][2],
        );
        let p2 = Vec3::new(
            decal.vertices[decal.indices[2] as usize][0],
            decal.vertices[decal.indices[2] as usize][1],
            decal.vertices[decal.indices[2] as usize][2],
        );
        assert!((p2 - p0).cross(p1 - p0).dot(Vec3::NEG_X) > 0.0);
    }
}
