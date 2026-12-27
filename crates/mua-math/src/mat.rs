// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Column-major 4x4 matrices.

use crate::{Quat, Vec3, Vec4};

/// A 4x4 matrix in **column-major** order, matching GLSL, HLSL and Metal.
///
/// Column-major so that a matrix is uploaded to a GPU without transposing.
/// `cols[i]` is the i-th basis vector, so `cols[3]` is the translation.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    /// Columns, in order. `cols[3]` is translation.
    pub cols: [Vec4; 4],
}

impl Default for Mat4 {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    /// The identity matrix.
    pub const IDENTITY: Self = Self {
        cols: [
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        ],
    };

    /// All elements zero.
    pub const ZERO: Self = Self { cols: [Vec4::ZERO; 4] };

    /// Builds from four columns.
    #[inline]
    #[must_use]
    pub const fn from_cols(c0: Vec4, c1: Vec4, c2: Vec4, c3: Vec4) -> Self {
        Self { cols: [c0, c1, c2, c3] }
    }

    /// Pure translation.
    #[inline]
    #[must_use]
    pub const fn from_translation(t: Vec3) -> Self {
        Self::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(t.x, t.y, t.z, 1.0),
        )
    }

    /// Non-uniform scale.
    #[inline]
    #[must_use]
    pub const fn from_scale(s: Vec3) -> Self {
        Self::from_cols(
            Vec4::new(s.x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, s.y, 0.0, 0.0),
            Vec4::new(0.0, 0.0, s.z, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Pure rotation from a unit quaternion.
    #[inline]
    #[must_use]
    pub fn from_quat(q: Quat) -> Self {
        let (x, y, z, w) = (q.x, q.y, q.z, q.w);
        let (x2, y2, z2) = (x + x, y + y, z + z);
        let (xx, xy, xz) = (x * x2, x * y2, x * z2);
        let (yy, yz, zz) = (y * y2, y * z2, z * z2);
        let (wx, wy, wz) = (w * x2, w * y2, w * z2);
        Self::from_cols(
            Vec4::new(1.0 - (yy + zz), xy + wz, xz - wy, 0.0),
            Vec4::new(xy - wz, 1.0 - (xx + zz), yz + wx, 0.0),
            Vec4::new(xz + wy, yz - wx, 1.0 - (xx + yy), 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Scale, then rotate, then translate — the order the engine always uses.
    #[inline]
    #[must_use]
    pub fn from_scale_rotation_translation(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
        let mut m = Self::from_quat(rotation);
        m.cols[0] *= scale.x;
        m.cols[1] *= scale.y;
        m.cols[2] *= scale.z;
        m.cols[3] = Vec4::new(translation.x, translation.y, translation.z, 1.0);
        m
    }

    /// Right-handed look-at view matrix, for a camera at `eye` looking at `target`.
    #[inline]
    #[must_use]
    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = (target - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Self::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    /// Right-handed perspective projection mapping depth to `[0, 1]`, which is
    /// what Vulkan, D3D12 and Metal expect.
    ///
    /// The GL backend converts to `[-1, 1]` at submission, rather than the
    /// engine carrying two conventions.
    #[inline]
    #[must_use]
    pub fn perspective_rh(fov_y_radians: f32, aspect: f32, near: f32, far: f32) -> Self {
        let t = 1.0 / (fov_y_radians * 0.5).tan(); // cot(fov/2)
        Self::from_cols(
            Vec4::new(t / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, t, 0.0, 0.0),
            Vec4::new(0.0, 0.0, far / (near - far), -1.0),
            Vec4::new(0.0, 0.0, (near * far) / (near - far), 0.0),
        )
    }

    /// Right-handed orthographic projection mapping depth to `[0, 1]`.
    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn orthographic_rh(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> Self {
        let rml = right - left;
        let tmb = top - bottom;
        let fmn = far - near;
        Self::from_cols(
            Vec4::new(2.0 / rml, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 2.0 / tmb, 0.0, 0.0),
            Vec4::new(0.0, 0.0, -1.0 / fmn, 0.0),
            Vec4::new(-(right + left) / rml, -(top + bottom) / tmb, -near / fmn, 1.0),
        )
    }

    /// Matrix product. `self` is applied after `rhs`.
    #[inline]
    #[must_use]
    pub fn mul_mat4(&self, rhs: &Self) -> Self {
        let mut out = Self::ZERO;
        for i in 0..4 {
            out.cols[i] = self.mul_vec4(rhs.cols[i]);
        }
        out
    }

    /// Transforms a homogeneous vector.
    #[inline]
    #[must_use]
    pub fn mul_vec4(&self, v: Vec4) -> Vec4 {
        self.cols[0] * v.x + self.cols[1] * v.y + self.cols[2] * v.z + self.cols[3] * v.w
    }

    /// Transforms a point — translation applies.
    #[inline]
    #[must_use]
    pub fn transform_point3(&self, p: Vec3) -> Vec3 {
        self.mul_vec4(p.extend(1.0)).truncate()
    }

    /// Transforms a direction — translation does not apply.
    #[inline]
    #[must_use]
    pub fn transform_vector3(&self, v: Vec3) -> Vec3 {
        self.mul_vec4(v.extend(0.0)).truncate()
    }

    /// Transposed copy.
    #[inline]
    #[must_use]
    pub fn transpose(&self) -> Self {
        let c = &self.cols;
        Self::from_cols(
            Vec4::new(c[0].x, c[1].x, c[2].x, c[3].x),
            Vec4::new(c[0].y, c[1].y, c[2].y, c[3].y),
            Vec4::new(c[0].z, c[1].z, c[2].z, c[3].z),
            Vec4::new(c[0].w, c[1].w, c[2].w, c[3].w),
        )
    }

    /// Row-major copy as a flat array, for APIs that want that order.
    #[inline]
    #[must_use]
    pub fn to_cols_array(&self) -> [f32; 16] {
        let c = &self.cols;
        [
            c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w, c[2].x, c[2].y, c[2].z,
            c[2].w, c[3].x, c[3].y, c[3].z, c[3].w,
        ]
    }

    /// `true` when every element differs by at most [`crate::EPSILON`].
    #[inline]
    #[must_use]
    pub fn approx_eq(&self, o: &Self) -> bool {
        (0..4).all(|i| self.cols[i].approx_eq(o.cols[i]))
    }
}

const _: () = assert!(std::mem::size_of::<Mat4>() == 64);
const _: () = assert!(std::mem::align_of::<Mat4>() == 16);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_a_no_op() {
        let p = Vec3::new(1.0, 2.0, 3.0);
        assert!(Mat4::IDENTITY.transform_point3(p).approx_eq(p));
        assert!(Mat4::IDENTITY.mul_mat4(&Mat4::IDENTITY).approx_eq(&Mat4::IDENTITY));
    }

    #[test]
    fn translation_moves_points_but_not_directions() {
        let m = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0));
        assert!(m.transform_point3(Vec3::ZERO).approx_eq(Vec3::new(10.0, 0.0, 0.0)));
        assert!(m.transform_vector3(Vec3::X).approx_eq(Vec3::X));
    }

    #[test]
    fn quaternion_and_matrix_rotation_agree() {
        let q = Quat::from_axis_angle(Vec3::new(0.3, 0.5, -0.8), 1.1);
        let m = Mat4::from_quat(q);
        let v = Vec3::new(1.0, -2.0, 3.0);
        assert!(m.transform_vector3(v).approx_eq(q.mul_vec3(v)));
    }

    #[test]
    fn srt_applies_scale_then_rotation_then_translation() {
        let s = Vec3::new(2.0, 2.0, 2.0);
        let r = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let t = Vec3::new(5.0, 0.0, 0.0);
        let m = Mat4::from_scale_rotation_translation(s, r, t);
        // X scaled to (2,0,0), rotated to (0,2,0), translated to (5,2,0).
        assert!(m.transform_point3(Vec3::X).approx_eq(Vec3::new(5.0, 2.0, 0.0)));
    }

    #[test]
    fn transpose_is_an_involution() {
        let m = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_rotation_y(0.4),
            Vec3::new(4.0, 5.0, 6.0),
        );
        assert!(m.transpose().transpose().approx_eq(&m));
    }

    #[test]
    fn look_at_puts_the_target_on_the_negative_z_axis() {
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let p = view.transform_point3(Vec3::ZERO);
        assert!(crate::approx_eq(p.x, 0.0));
        assert!(crate::approx_eq(p.y, 0.0));
        assert!(p.z < 0.0, "target should be in front of the camera, got z={}", p.z);
        assert!(crate::approx_eq(p.z, -5.0));
    }

    #[test]
    fn perspective_maps_near_to_zero_and_far_to_one() {
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, 1.0, 100.0);
        let near = proj.mul_vec4(Vec4::new(0.0, 0.0, -1.0, 1.0)).perspective_divide();
        let far = proj.mul_vec4(Vec4::new(0.0, 0.0, -100.0, 1.0)).perspective_divide();
        assert!(crate::approx_eq(near.z, 0.0), "near depth = {}", near.z);
        assert!(crate::approx_eq(far.z, 1.0), "far depth = {}", far.z);
    }

    #[test]
    fn orthographic_maps_the_box_corners_to_clip_space() {
        let proj = Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 1.0);
        let c = proj.transform_point3(Vec3::new(1.0, 1.0, 0.0));
        assert!(crate::approx_eq(c.x, 1.0));
        assert!(crate::approx_eq(c.y, 1.0));
        assert!(crate::approx_eq(c.z, 0.0));
    }

    #[test]
    fn multiplication_order_is_apply_rhs_first() {
        let t = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));
        let r = Mat4::from_quat(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2));
        // t * r: rotate, then translate.
        assert!(t.mul_mat4(&r).transform_point3(Vec3::X).approx_eq(Vec3::new(1.0, 1.0, 0.0)));
        // r * t: translate, then rotate.
        assert!(r.mul_mat4(&t).transform_point3(Vec3::ZERO).approx_eq(Vec3::new(0.0, 1.0, 0.0)));
    }
}
