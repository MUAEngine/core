// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Unit quaternions, used for all rotation in the engine.
//!
//! Rotation is stored as a quaternion rather than Euler angles because Euler
//! angles gimbal-lock and do not interpolate, and rather than a 3x3 matrix
//! because a quaternion is 16 bytes instead of 36 and composes with 16
//! multiplies instead of 27.

use crate::{Vec3, Vec4};

/// A rotation. Expected to be unit length; non-unit quaternions scale as well
/// as rotate, which is almost never what a caller wants.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    /// Imaginary X.
    pub x: f32,
    /// Imaginary Y.
    pub y: f32,
    /// Imaginary Z.
    pub z: f32,
    /// Real part.
    pub w: f32,
}

impl Default for Quat {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    /// No rotation.
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    /// Builds from raw components. Does not normalize.
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Rotation of `angle` radians about `axis`.
    ///
    /// `axis` is normalized internally, so a non-unit axis is handled rather
    /// than silently producing a scaling quaternion.
    #[inline]
    #[must_use]
    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let axis = axis.normalize();
        let (s, c) = (angle * 0.5).sin_cos();
        Self { x: axis.x * s, y: axis.y * s, z: axis.z * s, w: c }
    }

    /// Rotation about +X.
    #[inline]
    #[must_use]
    pub fn from_rotation_x(angle: f32) -> Self {
        Self::from_axis_angle(Vec3::X, angle)
    }

    /// Rotation about +Y.
    #[inline]
    #[must_use]
    pub fn from_rotation_y(angle: f32) -> Self {
        Self::from_axis_angle(Vec3::Y, angle)
    }

    /// Rotation about +Z.
    #[inline]
    #[must_use]
    pub fn from_rotation_z(angle: f32) -> Self {
        Self::from_axis_angle(Vec3::Z, angle)
    }

    /// Squared length.
    #[inline]
    #[must_use]
    pub fn length_squared(self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w
    }

    /// Length.
    #[inline]
    #[must_use]
    pub fn length(self) -> f32 {
        Vec4::new(self.x, self.y, self.z, self.w).length()
    }

    /// Unit quaternion in the same direction, or [`Self::IDENTITY`] if this one
    /// is degenerate.
    #[inline]
    #[must_use]
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len <= crate::EPSILON {
            Self::IDENTITY
        } else {
            let inv = 1.0 / len;
            Self { x: self.x * inv, y: self.y * inv, z: self.z * inv, w: self.w * inv }
        }
    }

    /// Inverse rotation. Correct only for unit quaternions, which is the
    /// invariant this type expects.
    #[inline]
    #[must_use]
    pub fn conjugate(self) -> Self {
        Self { x: -self.x, y: -self.y, z: -self.z, w: self.w }
    }

    /// Composes two rotations: `self` applied after `rhs`.
    #[inline]
    #[must_use]
    pub fn mul_quat(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
    }

    /// Rotates a vector.
    ///
    /// Uses the two-cross-product form, which is 18 multiplies against the 30
    /// of the naive `q * v * q^-1`.
    #[inline]
    #[must_use]
    pub fn mul_vec3(self, v: Vec3) -> Vec3 {
        let u = Vec3::new(self.x, self.y, self.z);
        let t = u.cross(v) * 2.0;
        v + t * self.w + u.cross(t)
    }

    /// Spherical linear interpolation; `t` is not clamped.
    ///
    /// Takes the shorter arc, and falls back to linear interpolation when the
    /// inputs are nearly parallel, where the spherical form loses precision.
    #[inline]
    #[must_use]
    pub fn slerp(self, mut other: Self, t: f32) -> Self {
        let mut cos = self.x * other.x + self.y * other.y + self.z * other.z + self.w * other.w;
        if cos < 0.0 {
            other = Self { x: -other.x, y: -other.y, z: -other.z, w: -other.w };
            cos = -cos;
        }
        if cos > 1.0 - crate::EPSILON {
            return Self {
                x: self.x + (other.x - self.x) * t,
                y: self.y + (other.y - self.y) * t,
                z: self.z + (other.z - self.z) * t,
                w: self.w + (other.w - self.w) * t,
            }
            .normalize();
        }
        let theta = cos.acos();
        let sin_theta = theta.sin();
        let a = (theta * (1.0 - t)).sin() / sin_theta;
        let b = (theta * t).sin() / sin_theta;
        Self {
            x: self.x * a + other.x * b,
            y: self.y * a + other.y * b,
            z: self.z * a + other.z * b,
            w: self.w * a + other.w * b,
        }
    }

    /// `true` when every component differs by at most [`crate::EPSILON`].
    #[inline]
    #[must_use]
    pub fn approx_eq(self, o: Self) -> bool {
        crate::approx_eq(self.x, o.x)
            && crate::approx_eq(self.y, o.y)
            && crate::approx_eq(self.z, o.z)
            && crate::approx_eq(self.w, o.w)
    }
}

const _: () = assert!(std::mem::size_of::<Quat>() == 16);
const _: () = assert!(std::mem::align_of::<Quat>() == 16);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_rotates_nothing() {
        let v = Vec3::new(1.0, 2.0, 3.0);
        assert!(Quat::IDENTITY.mul_vec3(v).approx_eq(v));
    }

    #[test]
    fn quarter_turn_about_z_maps_x_to_y() {
        let q = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        assert!(q.mul_vec3(Vec3::X).approx_eq(Vec3::Y));
    }

    #[test]
    fn quarter_turn_about_x_maps_y_to_z() {
        let q = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        assert!(q.mul_vec3(Vec3::Y).approx_eq(Vec3::Z));
    }

    #[test]
    fn conjugate_undoes_rotation() {
        let q = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0), 0.9);
        let v = Vec3::new(4.0, -5.0, 6.0);
        assert!(q.conjugate().mul_vec3(q.mul_vec3(v)).approx_eq(v));
    }

    #[test]
    fn composition_matches_sequential_application() {
        let a = Quat::from_rotation_x(0.3);
        let b = Quat::from_rotation_y(0.7);
        let v = Vec3::new(1.0, 2.0, 3.0);
        assert!(a.mul_quat(b).mul_vec3(v).approx_eq(a.mul_vec3(b.mul_vec3(v))));
    }

    #[test]
    fn rotation_preserves_length() {
        let q = Quat::from_axis_angle(Vec3::new(0.3, -0.5, 0.8), 1.7);
        let v = Vec3::new(1.0, 2.0, 3.0);
        assert!(crate::approx_eq(q.mul_vec3(v).length(), v.length()));
    }

    #[test]
    fn constructed_quaternions_are_unit_length() {
        for i in 0..64 {
            let q = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0), i as f32 * 0.1);
            assert!(crate::approx_eq(q.length(), 1.0), "i={i} len={}", q.length());
        }
    }

    #[test]
    fn slerp_endpoints_and_midpoint() {
        let a = Quat::IDENTITY;
        let b = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        assert!(a.slerp(b, 0.0).approx_eq(a));
        assert!(a.slerp(b, 1.0).approx_eq(b));
        let mid = a.slerp(b, 0.5);
        assert!(mid.approx_eq(Quat::from_rotation_z(std::f32::consts::FRAC_PI_4)));
    }

    #[test]
    fn slerp_takes_the_shorter_arc() {
        let a = Quat::IDENTITY;
        let b = Quat::new(0.0, 0.0, -0.0, -1.0); // same rotation, opposite sign
        assert!(crate::approx_eq(a.slerp(b, 0.5).length(), 1.0));
    }


}
