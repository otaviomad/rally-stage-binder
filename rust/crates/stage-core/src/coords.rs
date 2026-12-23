use glam::{DMat3, DMat4, DVec3};
use nalgebra::Matrix3;

/// Reflection matrix `C = diag(1, -1, 1)` bridging right-handed Z-up WRCG
/// and left-handed Z-up Unreal Engine 5.
const REFLECT_Y: DMat3 = DMat3::from_cols(
    DVec3::new(1.0, 0.0, 0.0),
    DVec3::new(0.0, -1.0, 0.0),
    DVec3::new(0.0, 0.0, 1.0),
);

/// Convert a WRCG world position (meters, Z-up, RH) into ACR/UE5 world position (cm, Z-up, LH).
/// `shift_m` is the stage anchor offset in WRCG meters (typically route centre).
#[inline]
pub fn ue_from_wrcg_pos(p_m: DVec3, shift_m: DVec3) -> DVec3 {
    let rel = p_m - shift_m;
    DVec3::new(rel.x * 100.0, -rel.y * 100.0, rel.z * 100.0)
}

/// Inverse of `ue_from_wrcg_pos`: convert UE5 cm back to WRCG meters.
#[inline]
pub fn wrcg_from_ue_pos(p_cm: DVec3, shift_m: DVec3) -> DVec3 {
    DVec3::new(p_cm.x * 0.01, -p_cm.y * 0.01, p_cm.z * 0.01) + shift_m
}

/// Convert a WRCG position (Z-up) into Kunos DM baked collision frame (Y-up): `(x, z, -y)`.
#[inline]
pub fn dm_from_wrcg(p: DVec3) -> DVec3 {
    DVec3::new(p.x, p.z, -p.y)
}

/// Conjugate a proper 3x3 rotation matrix from WRCG RH to UE5 LH: `R_ue = C * R_wrcg * C`.
#[inline]
pub fn ue_from_wrcg_rot(r_wrcg: DMat3) -> DMat3 {
    REFLECT_Y * r_wrcg * REFLECT_Y
}

/// Convert an axial vector (e.g. rotation axis) from WRCG RH to UE5 LH: `-(C * axis)`.
/// Because `det(C) = -1`, axial/pseudovectors pick up an extra sign flip.
#[inline]
pub fn ue_from_wrcg_axis(axis_wrcg: DVec3) -> DVec3 {
    -(REFLECT_Y * axis_wrcg)
}

/// UE5 `FRotator(Pitch, Yaw, Roll)` in degrees from a left-handed UE5 rotation matrix.
/// Matches Unreal Engine's `FMatrix::Rotator()` convention (intrinsic Z-Y-X / Roll-Pitch-Yaw).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UeRotator {
    pub pitch: f64,
    pub yaw: f64,
    pub roll: f64,
}

impl UeRotator {
    pub fn from_ue_matrix(r: DMat3) -> Self {
        // UE basis: X = col0 (forward), Y = col1 (right), Z = col2 (up)
        let x_axis = r.x_axis;
        let y_axis = r.y_axis;
        let z_axis = r.z_axis;

        let pitch = x_axis.z.clamp(-1.0, 1.0).asin().to_degrees();
        let yaw = x_axis.y.atan2(x_axis.x).to_degrees();

        // Compute roll by building unrolled Y axis and projecting
        let cy = yaw.to_radians().cos();
        let sy = yaw.to_radians().sin();
        let cp = pitch.to_radians().cos();

        let roll = if cp.abs() > 1e-6 {
            let unrolled_y = DVec3::new(-sy, cy, 0.0);
            z_axis
                .dot(unrolled_y)
                .atan2(y_axis.dot(unrolled_y))
                .to_degrees()
        } else {
            (-y_axis.x).atan2(y_axis.y).to_degrees()
        };

        Self { pitch, yaw, roll }
    }

    pub fn to_ue_matrix(self) -> DMat3 {
        let (sp, cp) = self.pitch.to_radians().sin_cos();
        let (sy, cy) = self.yaw.to_radians().sin_cos();
        let (sr, cr) = self.roll.to_radians().sin_cos();

        let x = DVec3::new(cp * cy, cp * sy, sp);
        let y = DVec3::new(sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp);
        let z = DVec3::new(-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp);
        DMat3::from_cols(x, y, z)
    }
}

/// Remove shear from an affine 4x4 transform matrix via polar SVD decomposition,
/// matching `wr_fixes.py:_patch_sheared_props`:
/// `R = U * V^T` (with `det(R) > 0`), `A' = R * diag(diag(R^T * A))`.
pub fn straighten_sheared_matrix(m: DMat4) -> DMat4 {
    let a = Matrix3::new(
        m.x_axis.x, m.y_axis.x, m.z_axis.x, m.x_axis.y, m.y_axis.y, m.z_axis.y, m.x_axis.z,
        m.y_axis.z, m.z_axis.z,
    );
    let svd = a.svd(true, true);
    let (Some(mut u), Some(v_t)) = (svd.u, svd.v_t) else {
        return m;
    };
    let mut r = u * v_t;
    if r.determinant() < 0.0 {
        // Flip sign of last column of U so det(R) = +1
        for row in 0..3 {
            u[(row, 2)] = -u[(row, 2)];
        }
        r = u * v_t;
    }
    let rt_a = r.transpose() * a;
    let s = Matrix3::from_diagonal(&nalgebra::Vector3::new(
        rt_a[(0, 0)],
        rt_a[(1, 1)],
        rt_a[(2, 2)],
    ));
    let clean = r * s;
    DMat4::from_cols(
        glam::DVec4::new(clean[(0, 0)], clean[(1, 0)], clean[(2, 0)], 0.0),
        glam::DVec4::new(clean[(0, 1)], clean[(1, 1)], clean[(2, 1)], 0.0),
        glam::DVec4::new(clean[(0, 2)], clean[(1, 2)], clean[(2, 2)], 0.0),
        m.w_axis,
    )
}

/// Returns true if a 3x3 linear transform flips orientation (`det < 0`),
/// requiring triangle index winding reversal (`[i0, i2, i1]`).
#[inline]
pub fn flips_winding(m: DMat3) -> bool {
    m.determinant() < 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_wrcg_ue_position() {
        let shift = DVec3::new(100.0, -250.0, 50.0);
        let p = DVec3::new(112.5, -240.0, 55.25);
        let ue = ue_from_wrcg_pos(p, shift);
        assert!((ue - DVec3::new(1250.0, -1000.0, 525.0)).length() < 1e-9);
        let back = wrcg_from_ue_pos(ue, shift);
        assert!((back - p).length() < 1e-9);
    }

    #[test]
    fn rotator_roundtrip() {
        let rot = UeRotator {
            pitch: 12.5,
            yaw: -45.0,
            roll: 7.25,
        };
        let m = rot.to_ue_matrix();
        let back = UeRotator::from_ue_matrix(m);
        let m2 = back.to_ue_matrix();
        for c in 0..3 {
            assert!((m.col(c) - m2.col(c)).length() < 1e-6);
        }
    }

    #[test]
    fn polar_svd_removes_shear() {
        let sheared = DMat4::from_cols_array(&[
            2.0, 0.3, 0.0, 0.0, 0.4, 3.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 10.0, 20.0, 30.0, 1.0,
        ]);
        let clean = straighten_sheared_matrix(sheared);
        let x = clean.x_axis.truncate();
        let y = clean.y_axis.truncate();
        let z = clean.z_axis.truncate();
        assert!(x.dot(y).abs() < 1e-9);
        assert!(x.dot(z).abs() < 1e-9);
        assert!(y.dot(z).abs() < 1e-9);
        assert_eq!(clean.w_axis, sheared.w_axis);
    }
}
