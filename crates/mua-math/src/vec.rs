// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Vector types.

use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

macro_rules! impl_vec_ops {
    ($t:ident { $($f:ident),+ }) => {
        impl Add for $t {
            type Output = Self;
            #[inline]
            fn add(self, o: Self) -> Self { Self { $($f: self.$f + o.$f),+ } }
        }
        impl Sub for $t {
            type Output = Self;
            #[inline]
            fn sub(self, o: Self) -> Self { Self { $($f: self.$f - o.$f),+ } }
        }
        impl Mul<f32> for $t {
            type Output = Self;
            #[inline]
            fn mul(self, s: f32) -> Self { Self { $($f: self.$f * s),+ } }
        }
        impl Mul<$t> for f32 {
            type Output = $t;
            #[inline]
            fn mul(self, v: $t) -> $t { v * self }
        }
        impl Div<f32> for $t {
            type Output = Self;
            #[inline]
            fn div(self, s: f32) -> Self { Self { $($f: self.$f / s),+ } }
        }
        impl Neg for $t {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self { Self { $($f: -self.$f),+ } }
        }
        impl AddAssign for $t {
            #[inline]
            fn add_assign(&mut self, o: Self) { $(self.$f += o.$f;)+ }
        }
        impl SubAssign for $t {
            #[inline]
            fn sub_assign(&mut self, o: Self) { $(self.$f -= o.$f;)+ }
        }
        impl MulAssign<f32> for $t {
            #[inline]
            fn mul_assign(&mut self, s: f32) { $(self.$f *= s;)+ }
        }
        impl $t {
            /// Dot product.
            #[inline]
            #[must_use]
            pub fn dot(self, o: Self) -> f32 { 0.0 $(+ self.$f * o.$f)+ }

            /// Squared length. Prefer this to [`Self::length`] when comparing.
            #[inline]
            #[must_use]
            pub fn length_squared(self) -> f32 { self.dot(self) }

            /// Euclidean length.
            #[inline]
            #[must_use]
            pub fn length(self) -> f32 { self.length_squared().sqrt() }

            /// Unit vector in the same direction.
            ///
            /// Returns [`Self::ZERO`] when the length is below
            /// [`crate::EPSILON`], rather than producing `NaN`.
            #[inline]
            #[must_use]
            pub fn normalize(self) -> Self {
                let len = self.length();
                if len <= crate::EPSILON { Self::ZERO } else { self / len }
            }

            /// Linear interpolation; `t` is not clamped.
            #[inline]
            #[must_use]
            pub fn lerp(self, o: Self, t: f32) -> Self {
                Self { $($f: self.$f + (o.$f - self.$f) * t),+ }
            }

            /// Component-wise minimum.
            #[inline]
            #[must_use]
            pub fn min(self, o: Self) -> Self {
                Self { $($f: if self.$f < o.$f { self.$f } else { o.$f }),+ }
            }

            /// Component-wise maximum.
            #[inline]
            #[must_use]
            pub fn max(self, o: Self) -> Self {
                Self { $($f: if self.$f > o.$f { self.$f } else { o.$f }),+ }
            }

            /// `true` when every component differs by at most [`crate::EPSILON`].
            #[inline]
            #[must_use]
            pub fn approx_eq(self, o: Self) -> bool {
                true $(&& crate::approx_eq(self.$f, o.$f))+
            }
        }
    };
}

/// Two-component vector.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    /// X component.
    pub x: f32,
    /// Y component.
    pub y: f32,
}

/// Three-component vector. Positions, directions and normals.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    /// X component.
    pub x: f32,
    /// Y component.
    pub y: f32,
    /// Z component.
    pub z: f32,
}

/// Four-component vector. 16 bytes, 16-byte aligned, so a slice maps onto
/// 128-bit SIMD registers without reshuffling.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec4 {
    /// X component.
    pub x: f32,
    /// Y component.
    pub y: f32,
    /// Z component.
    pub z: f32,
    /// W component.
    pub w: f32,
}

impl_vec_ops!(Vec2 { x, y });
impl_vec_ops!(Vec3 { x, y, z });
impl_vec_ops!(Vec4 { x, y, z, w });

impl Vec2 {
    /// All components zero.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    /// All components one.
    pub const ONE: Self = Self { x: 1.0, y: 1.0 };

    /// Builds a vector from components.
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

impl Vec3 {
    /// All components zero.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    /// All components one.
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0 };
    /// Unit vector along +X.
    pub const X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    /// Unit vector along +Y.
    pub const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    /// Unit vector along +Z.
    pub const Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    /// Builds a vector from components.
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Right-handed cross product.
    #[inline]
    #[must_use]
    pub fn cross(self, o: Self) -> Self {
        Self {
            x: self.y * o.z - self.z * o.y,
            y: self.z * o.x - self.x * o.z,
            z: self.x * o.y - self.y * o.x,
        }
    }

    /// Extends to a [`Vec4`] with the given `w`.
    #[inline]
    #[must_use]
    pub const fn extend(self, w: f32) -> Vec4 {
        Vec4 { x: self.x, y: self.y, z: self.z, w }
    }
}

impl Vec4 {
    /// All components zero.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 0.0 };
    /// All components one.
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0, w: 1.0 };

    /// Builds a vector from components.
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Drops the `w` component.
    #[inline]
    #[must_use]
    pub const fn truncate(self) -> Vec3 {
        Vec3 { x: self.x, y: self.y, z: self.z }
    }

    /// Divides `xyz` by `w`, the perspective divide.
    ///
    /// Returns [`Vec3::ZERO`] when `w` is below [`crate::EPSILON`], rather than
    /// producing `NaN`.
    #[inline]
    #[must_use]
    pub fn perspective_divide(self) -> Vec3 {
        let w = if self.w < 0.0 { -self.w } else { self.w };
        if w <= crate::EPSILON {
            Vec3::ZERO
        } else {
            Vec3 { x: self.x / self.w, y: self.y / self.w, z: self.z / self.w }
        }
    }
}

// Layout assertions. A struct that silently grows past these is a performance
// regression no profiler attributes correctly.
const _: () = assert!(std::mem::size_of::<Vec2>() == 8);
const _: () = assert!(std::mem::size_of::<Vec3>() == 12);
const _: () = assert!(std::mem::size_of::<Vec4>() == 16);
const _: () = assert!(std::mem::align_of::<Vec4>() == 16);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_and_length() {
        assert!(crate::approx_eq(Vec3::new(1.0, 2.0, 3.0).dot(Vec3::new(4.0, 5.0, 6.0)), 32.0));
        assert!(crate::approx_eq(Vec3::new(3.0, 4.0, 0.0).length(), 5.0));
        assert!(crate::approx_eq(Vec3::new(3.0, 4.0, 0.0).length_squared(), 25.0));
    }

    #[test]
    fn cross_is_right_handed() {
        assert!(Vec3::X.cross(Vec3::Y).approx_eq(Vec3::Z));
        assert!(Vec3::Y.cross(Vec3::Z).approx_eq(Vec3::X));
        assert!(Vec3::Z.cross(Vec3::X).approx_eq(Vec3::Y));
    }

    #[test]
    fn normalize_of_zero_is_zero_not_nan() {
        let n = Vec3::ZERO.normalize();
        assert!(n.approx_eq(Vec3::ZERO));
        assert!(!n.x.is_nan());
    }

    #[test]
    fn normalize_gives_unit_length() {
        let n = Vec3::new(1.0, 2.0, 3.0).normalize();
        assert!(crate::approx_eq(n.length(), 1.0));
    }

    #[test]
    fn perspective_divide_of_zero_w_is_zero_not_nan() {
        let v = Vec4::new(1.0, 2.0, 3.0, 0.0).perspective_divide();
        assert!(v.approx_eq(Vec3::ZERO));
        assert!(!v.x.is_nan());
    }

    #[test]
    fn lerp_endpoints_and_midpoint() {
        let a = Vec3::ZERO;
        let b = Vec3::new(10.0, 20.0, 30.0);
        assert!(a.lerp(b, 0.0).approx_eq(a));
        assert!(a.lerp(b, 1.0).approx_eq(b));
        assert!(a.lerp(b, 0.5).approx_eq(Vec3::new(5.0, 10.0, 15.0)));
    }

}
