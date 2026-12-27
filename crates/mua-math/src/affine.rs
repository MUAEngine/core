// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Compact affine transforms.

use crate::{Mat4, Quat, Vec3, Vec4};

/// A 3x4 column-major affine transform: rotation, scale and translation with no
/// projective row.
///
/// # Why this exists
///
/// This is what the engine stores per entity, not [`Mat4`]. A 4x4 matrix spends
/// 16 of its 64 bytes on a row that is always `(0, 0, 0, 1)` for a model
/// transform. At one million entities that is 16 MB of memory bandwidth per
/// full traversal, moved for nothing.
///
/// # Layout and access pattern
///
/// 64 bytes, 16-byte aligned, exactly one cache line on every tier-1 target.
/// Written once per frame by the transform pass and read linearly in bulk by
/// culling and command recording, so the packing matters more than the
/// convenience of a square matrix.
///
/// The fourth `Vec4` is padding, present so the type lands on a cache-line
/// boundary. Hot per-entity data must not be placed in it — put it in a
/// separate component, per the hot/cold rule in the performance model.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine3 {
    /// First basis vector, `w` unused.
    pub x_axis: Vec4,
    /// Second basis vector, `w` unused.
    pub y_axis: Vec4,
    /// Third basis vector, `w` unused.
    pub z_axis: Vec4,
    /// Translation in `xyz`; `w` is padding to a cache line and is not read.
    pub translation: Vec4,
}

impl Default for Affine3 {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Affine3 {
    /// No transform.
    pub const IDENTITY: Self = Self {
        x_axis: Vec4::new(1.0, 0.0, 0.0, 0.0),
        y_axis: Vec4::new(0.0, 1.0, 0.0, 0.0),
        z_axis: Vec4::new(0.0, 0.0, 1.0, 0.0),
        translation: Vec4::new(0.0, 0.0, 0.0, 1.0),
    };

    /// Pure translation.
    #[inline]
    #[must_use]
    pub const fn from_translation(t: Vec3) -> Self {
        Self { translation: Vec4::new(t.x, t.y, t.z, 1.0), ..Self::IDENTITY }
    }

    /// Pure rotation.
    #[inline]
    #[must_use]
    pub fn from_quat(q: Quat) -> Self {
        let m = Mat4::from_quat(q);
        Self {
            x_axis: m.cols[0],
            y_axis: m.cols[1],
            z_axis: m.cols[2],
            translation: Vec4::new(0.0, 0.0, 0.0, 1.0),
        }
    }

    /// Scale, then rotate, then translate.
    #[inline]
    #[must_use]
    pub fn from_scale_rotation_translation(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
        let m = Mat4::from_quat(rotation);
        Self {
            x_axis: m.cols[0] * scale.x,
            y_axis: m.cols[1] * scale.y,
            z_axis: m.cols[2] * scale.z,
            translation: Vec4::new(translation.x, translation.y, translation.z, 1.0),
        }
    }

    /// Transforms a point — translation applies.
    #[inline]
    #[must_use]
    pub fn transform_point3(&self, p: Vec3) -> Vec3 {
        (self.x_axis * p.x + self.y_axis * p.y + self.z_axis * p.z + self.translation).truncate()
    }

    /// Transforms a direction — translation does not apply.
    #[inline]
    #[must_use]
    pub fn transform_vector3(&self, v: Vec3) -> Vec3 {
        (self.x_axis * v.x + self.y_axis * v.y + self.z_axis * v.z).truncate()
    }

    /// Composes two transforms. `self` is applied after `rhs`.
    #[inline]
    #[must_use]
    pub fn mul_affine(&self, rhs: &Self) -> Self {
        Self {
            x_axis: self.transform_vector3(rhs.x_axis.truncate()).extend(0.0),
            y_axis: self.transform_vector3(rhs.y_axis.truncate()).extend(0.0),
            z_axis: self.transform_vector3(rhs.z_axis.truncate()).extend(0.0),
            translation: self.transform_point3(rhs.translation.truncate()).extend(1.0),
        }
    }

    /// Widens to a full [`Mat4`], for upload to a GPU.
    #[inline]
    #[must_use]
    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_cols(
            self.x_axis.truncate().extend(0.0),
            self.y_axis.truncate().extend(0.0),
            self.z_axis.truncate().extend(0.0),
            self.translation.truncate().extend(1.0),
        )
    }

    /// Translation component.
    #[inline]
    #[must_use]
    pub const fn translation(&self) -> Vec3 {
        self.translation.truncate()
    }

    /// `true` when every element differs by at most [`crate::EPSILON`].
    #[inline]
    #[must_use]
    pub fn approx_eq(&self, o: &Self) -> bool {
        self.x_axis.approx_eq(o.x_axis)
            && self.y_axis.approx_eq(o.y_axis)
            && self.z_axis.approx_eq(o.z_axis)
            && self.translation.truncate().approx_eq(o.translation.truncate())
    }
}

// One cache line, exactly. This assertion is the point of the type.
const _: () = assert!(std::mem::size_of::<Affine3>() == 64);
const _: () = assert!(std::mem::align_of::<Affine3>() == 16);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_a_no_op() {
        let p = Vec3::new(1.0, 2.0, 3.0);
        assert!(Affine3::IDENTITY.transform_point3(p).approx_eq(p));
    }

    #[test]
    fn agrees_with_mat4_for_the_same_transform() {
        let s = Vec3::new(1.5, 2.0, 0.5);
        let r = Quat::from_axis_angle(Vec3::new(0.2, -0.7, 0.4), 1.3);
        let t = Vec3::new(3.0, -4.0, 5.0);
        let a = Affine3::from_scale_rotation_translation(s, r, t);
        let m = Mat4::from_scale_rotation_translation(s, r, t);
        let p = Vec3::new(1.0, 2.0, 3.0);
        assert!(a.transform_point3(p).approx_eq(m.transform_point3(p)));
        assert!(a.transform_vector3(p).approx_eq(m.transform_vector3(p)));
        assert!(a.to_mat4().approx_eq(&m));
    }

    #[test]
    fn composition_agrees_with_mat4() {
        let a = Affine3::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_x(0.5),
            Vec3::new(1.0, 0.0, 0.0),
        );
        let b = Affine3::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_y(0.9),
            Vec3::new(0.0, 2.0, 0.0),
        );
        let composed = a.mul_affine(&b);
        let expected = a.to_mat4().mul_mat4(&b.to_mat4());
        assert!(composed.to_mat4().approx_eq(&expected));
    }

    #[test]
    fn translation_accessor_round_trips() {
        let t = Vec3::new(7.0, -8.0, 9.0);
        assert!(Affine3::from_translation(t).translation().approx_eq(t));
    }

    #[test]
    fn fits_exactly_one_cache_line() {
        assert_eq!(std::mem::size_of::<Affine3>(), 64);
        assert_eq!(std::mem::size_of::<Affine3>(), std::mem::size_of::<Mat4>());
    }
}
