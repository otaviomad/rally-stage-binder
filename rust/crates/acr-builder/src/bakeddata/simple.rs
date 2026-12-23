//! ACR 0.7 `BakedSimpleCollisionData` (`SimpleColliderAggregatedData`) primitive colliders.
//!
//! Verified byte-for-byte against official cooked UE 5.6 `DA_MainMenuWalesBakedData.uexp`
//! (2,398 `SimpleColliderAggregatedData` entries: 90 `KBoxElem`s, 2,678 `KSphylElem`s) and
//! `bin/acr_stage.usmap`.
//!
//! Official ACR 0.7 stages encode tree trunks (`PM_WallWoodTreeTrunks`), poles
//! (`PM_WallMetalPole` / `PM_WallWoodPole`), and barriers (`PM_WallPlasticBarrier` /
//! `PM_WallConcrete`) as clean primitive capsules, boxes, and spheres here instead of heavy
//! triangle soup.

use anyhow::{Result, bail};
use ue_asset::properties::UnversionedHeader;

use super::io::{
    is_zero_vec3, read_f32, read_fname, read_futf8string, read_i32, read_u8, read_u32,
    read_vec3_f64, write_fname, write_futf8string, write_vec3_f64,
};

/// Default `ECollisionEnabled::QueryAndPhysics` byte value (`3`) observed in cooked ACR 0.7 colliders.
pub const COLLISION_ENABLED_QUERY_AND_PHYSICS: u8 = 3;

/// UE 5.6 `FKBoxElem` serialized inside `SimpleColliderAggregatedData.Boxes`.
///
/// Unversioned schema slot order (derived fields before `FKShapeElem` base fields):
/// `0: Center`, `1: Rotation`, `2: X`, `3: Y`, `4: Z`,
/// `5: RestOffset`, `6: Name`, `7: bContributeToMass`, `8: CollisionEnabled`.
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleBoxCollider {
    /// Center position in UE Z-up cm.
    pub center: [f64; 3],
    /// Euler rotation `(pitch, yaw, roll)` in degrees.
    pub rotation: [f64; 3],
    /// Full X extent (cm) — `half_extents[0] * 2.0` in UE `FKBoxElem`.
    pub x: f32,
    /// Full Y extent (cm) — `half_extents[1] * 2.0` in UE `FKBoxElem`.
    pub y: f32,
    /// Full Z extent (cm) — `half_extents[2] * 2.0` in UE `FKBoxElem`.
    pub z: f32,
    pub rest_offset: f32,
    pub name: (i32, i32),
    pub contribute_to_mass: bool,
    pub collision_enabled: u8,
}

impl SimpleBoxCollider {
    /// Construct a box collider from center (cm), Euler `(pitch, yaw, roll)` degrees, and
    /// **half-extents** `[hx, hy, hz]` (cm). Converts half-extents to UE `FKBoxElem` full extents.
    pub fn from_half_extents(
        center: [f64; 3],
        rotation_deg: [f64; 3],
        half_extents: [f32; 3],
    ) -> Self {
        Self {
            center,
            rotation: rotation_deg,
            x: (half_extents[0].abs() * 2.0).max(1.0),
            y: (half_extents[1].abs() * 2.0).max(1.0),
            z: (half_extents[2].abs() * 2.0).max(1.0),
            rest_offset: 0.0,
            name: (0, 0),
            contribute_to_mass: true,
            collision_enabled: COLLISION_ENABLED_QUERY_AND_PHYSICS,
        }
    }

    /// Return the collider's half-extents `[x/2, y/2, z/2]` in cm.
    pub fn half_extents(&self) -> [f32; 3] {
        [self.x * 0.5, self.y * 0.5, self.z * 0.5]
    }

    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut out = Self {
            center: [0.0; 3],
            rotation: [0.0; 3],
            x: 0.0,
            y: 0.0,
            z: 0.0,
            rest_offset: 0.0,
            name: (0, 0),
            contribute_to_mass: false,
            collision_enabled: 0,
        };
        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => out.center = read_vec3_f64(data, pos)?,
                1 => out.rotation = read_vec3_f64(data, pos)?,
                2 => out.x = read_f32(data, pos)?,
                3 => out.y = read_f32(data, pos)?,
                4 => out.z = read_f32(data, pos)?,
                5 => out.rest_offset = read_f32(data, pos)?,
                6 => out.name = read_fname(data, pos)?,
                7 => out.contribute_to_mass = read_u8(data, pos)? != 0,
                8 => out.collision_enabled = read_u8(data, pos)?,
                other => bail!("Unexpected KBoxElem slot {other} at offset {}", *pos),
            }
        }
        Ok(out)
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        let slots = [
            (0, is_zero_vec3(self.center)),
            (1, is_zero_vec3(self.rotation)),
            (2, self.x == 0.0),
            (3, self.y == 0.0),
            (4, self.z == 0.0),
            (5, self.rest_offset == 0.0),
            (6, self.name == (0, 0)),
            (7, false),
            (8, self.collision_enabled == 0),
        ];
        UnversionedHeader::from_slots(&slots).write(out);
        if !slots[0].1 {
            write_vec3_f64(self.center, out);
        }
        if !slots[1].1 {
            write_vec3_f64(self.rotation, out);
        }
        if !slots[2].1 {
            out.extend_from_slice(&self.x.to_le_bytes());
        }
        if !slots[3].1 {
            out.extend_from_slice(&self.y.to_le_bytes());
        }
        if !slots[4].1 {
            out.extend_from_slice(&self.z.to_le_bytes());
        }
        if !slots[5].1 {
            out.extend_from_slice(&self.rest_offset.to_le_bytes());
        }
        if !slots[6].1 {
            write_fname(self.name, out);
        }
        if !slots[7].1 {
            out.push(u8::from(self.contribute_to_mass));
        }
        if !slots[8].1 {
            out.push(self.collision_enabled);
        }
    }
}

/// UE 5.6 `FKSphereElem` serialized inside `SimpleColliderAggregatedData.Spheres`.
///
/// Unversioned schema slot order:
/// `0: Center`, `1: Radius`, `2: RestOffset`, `3: Name`, `4: bContributeToMass`, `5: CollisionEnabled`.
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleSphereCollider {
    /// Center position in UE Z-up cm.
    pub center: [f64; 3],
    /// Sphere radius in cm.
    pub radius: f32,
    pub rest_offset: f32,
    pub name: (i32, i32),
    pub contribute_to_mass: bool,
    pub collision_enabled: u8,
}

impl SimpleSphereCollider {
    pub fn new(center: [f64; 3], radius: f32) -> Self {
        Self {
            center,
            radius: radius.abs().max(1.0),
            rest_offset: 0.0,
            name: (0, 0),
            contribute_to_mass: true,
            collision_enabled: COLLISION_ENABLED_QUERY_AND_PHYSICS,
        }
    }

    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut out = Self {
            center: [0.0; 3],
            radius: 0.0,
            rest_offset: 0.0,
            name: (0, 0),
            contribute_to_mass: false,
            collision_enabled: 0,
        };
        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => out.center = read_vec3_f64(data, pos)?,
                1 => out.radius = read_f32(data, pos)?,
                2 => out.rest_offset = read_f32(data, pos)?,
                3 => out.name = read_fname(data, pos)?,
                4 => out.contribute_to_mass = read_u8(data, pos)? != 0,
                5 => out.collision_enabled = read_u8(data, pos)?,
                other => bail!("Unexpected KSphereElem slot {other} at offset {}", *pos),
            }
        }
        Ok(out)
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        let slots = [
            (0, is_zero_vec3(self.center)),
            (1, self.radius == 0.0),
            (2, self.rest_offset == 0.0),
            (3, self.name == (0, 0)),
            (4, false),
            (5, self.collision_enabled == 0),
        ];
        UnversionedHeader::from_slots(&slots).write(out);
        if !slots[0].1 {
            write_vec3_f64(self.center, out);
        }
        if !slots[1].1 {
            out.extend_from_slice(&self.radius.to_le_bytes());
        }
        if !slots[2].1 {
            out.extend_from_slice(&self.rest_offset.to_le_bytes());
        }
        if !slots[3].1 {
            write_fname(self.name, out);
        }
        if !slots[4].1 {
            out.push(u8::from(self.contribute_to_mass));
        }
        if !slots[5].1 {
            out.push(self.collision_enabled);
        }
    }
}

/// UE 5.6 `FKSphylElem` (capsule) serialized inside `SimpleColliderAggregatedData.Capsules`.
///
/// Unversioned schema slot order:
/// `0: Center`, `1: Rotation`, `2: Radius`, `3: Length`,
/// `4: RestOffset`, `5: Name`, `6: bContributeToMass`, `7: CollisionEnabled`.
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleCapsuleCollider {
    /// Center position in UE Z-up cm.
    pub center: [f64; 3],
    /// Euler rotation `(pitch, yaw, roll)` in degrees.
    pub rotation: [f64; 3],
    /// Capsule cylinder radius in cm.
    pub radius: f32,
    /// Capsule cylinder straight-segment length in cm (`2 * half_height`).
    pub length: f32,
    pub rest_offset: f32,
    pub name: (i32, i32),
    pub contribute_to_mass: bool,
    pub collision_enabled: u8,
}

impl SimpleCapsuleCollider {
    /// Construct a capsule collider (ideal for tree trunks & poles) from center (cm),
    /// rotation `(pitch, yaw, roll)` degrees, radius (cm), and **half-height** (cm).
    pub fn from_half_height(
        center: [f64; 3],
        rotation_deg: [f64; 3],
        radius: f32,
        half_height: f32,
    ) -> Self {
        Self {
            center,
            rotation: rotation_deg,
            radius: radius.abs().max(1.0),
            length: (half_height.abs() * 2.0).max(1.0),
            rest_offset: 0.0,
            name: (0, 0),
            contribute_to_mass: true,
            collision_enabled: COLLISION_ENABLED_QUERY_AND_PHYSICS,
        }
    }

    /// Return the capsule's straight-segment half-height (`length * 0.5`) in cm.
    pub fn half_height(&self) -> f32 {
        self.length * 0.5
    }

    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut out = Self {
            center: [0.0; 3],
            rotation: [0.0; 3],
            radius: 0.0,
            length: 0.0,
            rest_offset: 0.0,
            name: (0, 0),
            contribute_to_mass: false,
            collision_enabled: 0,
        };
        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => out.center = read_vec3_f64(data, pos)?,
                1 => out.rotation = read_vec3_f64(data, pos)?,
                2 => out.radius = read_f32(data, pos)?,
                3 => out.length = read_f32(data, pos)?,
                4 => out.rest_offset = read_f32(data, pos)?,
                5 => out.name = read_fname(data, pos)?,
                6 => out.contribute_to_mass = read_u8(data, pos)? != 0,
                7 => out.collision_enabled = read_u8(data, pos)?,
                other => bail!("Unexpected KSphylElem slot {other} at offset {}", *pos),
            }
        }
        Ok(out)
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        let slots = [
            (0, is_zero_vec3(self.center)),
            (1, is_zero_vec3(self.rotation)),
            (2, self.radius == 0.0),
            (3, self.length == 0.0),
            (4, self.rest_offset == 0.0),
            (5, self.name == (0, 0)),
            (6, false),
            (7, self.collision_enabled == 0),
        ];
        UnversionedHeader::from_slots(&slots).write(out);
        if !slots[0].1 {
            write_vec3_f64(self.center, out);
        }
        if !slots[1].1 {
            write_vec3_f64(self.rotation, out);
        }
        if !slots[2].1 {
            out.extend_from_slice(&self.radius.to_le_bytes());
        }
        if !slots[3].1 {
            out.extend_from_slice(&self.length.to_le_bytes());
        }
        if !slots[4].1 {
            out.extend_from_slice(&self.rest_offset.to_le_bytes());
        }
        if !slots[5].1 {
            write_fname(self.name, out);
        }
        if !slots[6].1 {
            out.push(u8::from(self.contribute_to_mass));
        }
        if !slots[7].1 {
            out.push(self.collision_enabled);
        }
    }
}

/// Single Kunos DM `SimpleColliderAggregatedData` entry in
/// `BakedDataContainer.BakedSimpleCollisionData` (USMAP slot 1).
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleColliderAggregatedData {
    pub boxes: Vec<SimpleBoxCollider>,
    pub spheres: Vec<SimpleSphereCollider>,
    pub capsules: Vec<SimpleCapsuleCollider>,
    /// `FPackageIndex` negative import index referencing a `DMPhysicalMaterial`.
    pub phys_material_import: i32,
    /// `Owner` `FSoftObjectPath`: `PackageName` (`FName` index + number).
    pub owner_package_name: (i32, i32),
    /// `Owner` `FSoftObjectPath`: `AssetName` (`FName` index + number).
    pub owner_asset_name: (i32, i32),
    /// `Owner` `FSoftObjectPath`: `SubPathString`.
    pub owner_sub_path: String,
}

impl SimpleColliderAggregatedData {
    pub fn primitive_count(&self) -> usize {
        self.boxes.len() + self.spheres.len() + self.capsules.len()
    }

    pub(crate) fn parse(data: &[u8], pos: &mut usize) -> Result<Self> {
        let hdr = UnversionedHeader::read(data, pos)?;
        let mut boxes = Vec::new();
        let mut spheres = Vec::new();
        let mut capsules = Vec::new();
        let mut phys_material_import = 0i32;
        let mut owner_package_name = (0, 0);
        let mut owner_asset_name = (0, 0);
        let mut owner_sub_path = String::new();

        for (slot, is_zero) in hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => {
                    let count = read_u32(data, pos)? as usize;
                    boxes = Vec::with_capacity(count);
                    for _ in 0..count {
                        boxes.push(SimpleBoxCollider::parse(data, pos)?);
                    }
                }
                1 => {
                    let count = read_u32(data, pos)? as usize;
                    spheres = Vec::with_capacity(count);
                    for _ in 0..count {
                        spheres.push(SimpleSphereCollider::parse(data, pos)?);
                    }
                }
                2 => {
                    let count = read_u32(data, pos)? as usize;
                    capsules = Vec::with_capacity(count);
                    for _ in 0..count {
                        capsules.push(SimpleCapsuleCollider::parse(data, pos)?);
                    }
                }
                3 => phys_material_import = read_i32(data, pos)?,
                4 => {
                    owner_package_name = read_fname(data, pos)?;
                    owner_asset_name = read_fname(data, pos)?;
                    owner_sub_path = read_futf8string(data, pos)?;
                }
                other => bail!(
                    "Unexpected SimpleColliderAggregatedData slot {other} at offset {}",
                    *pos
                ),
            }
        }

        Ok(Self {
            boxes,
            spheres,
            capsules,
            phys_material_import,
            owner_package_name,
            owner_asset_name,
            owner_sub_path,
        })
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        // Matches cooked ACR 0.7 layout: all 5 slots non-zero-masked (`00 0B`).
        UnversionedHeader::from_slots(&[
            (0, false),
            (1, false),
            (2, false),
            (3, false),
            (4, false),
        ])
        .write(out);

        out.extend_from_slice(&(self.boxes.len() as u32).to_le_bytes());
        for b in &self.boxes {
            b.write_to(out);
        }

        out.extend_from_slice(&(self.spheres.len() as u32).to_le_bytes());
        for s in &self.spheres {
            s.write_to(out);
        }

        out.extend_from_slice(&(self.capsules.len() as u32).to_le_bytes());
        for c in &self.capsules {
            c.write_to(out);
        }

        out.extend_from_slice(&self.phys_material_import.to_le_bytes());
        write_fname(self.owner_package_name, out);
        write_fname(self.owner_asset_name, out);
        write_futf8string(&self.owner_sub_path, out);
    }
}
