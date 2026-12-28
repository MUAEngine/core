// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! SIMD-friendly math for MUA Engine.
//!
//! Every type is `#[repr(C)]` and asserts its size at compile time, so a struct
//! cannot silently grow past the layout the engine assumes. See the performance
//! model's memory budget.
//!
//! Layout notes, which matter more than the API here:
//!
//! - [`Vec4`] and [`Quat`] are 16 bytes and 16-byte aligned, so a slice of them
//!   maps directly onto 128-bit SIMD registers.
//! - [`Mat4`] is column-major, matching GLSL, HLSL and Metal, so a matrix is
//!   uploaded to a GPU without transposing.
//! - [`Affine3`] is a 3x4 column-major transform. It is what the engine actually
//!   stores per entity, because a full 4x4 wastes 16 bytes per entity on a row
//!   that is always `(0, 0, 0, 1)`.
//!
//! Transcendental functions come from `std`, which lowers to hardware
//! instructions. An earlier revision hand-rolled `no_std` approximations; they
//! were slower, less accurate, and solved a constraint nobody had.

mod affine;
mod mat;
mod pick;
mod quat;
mod vec;

pub use affine::Affine3;
pub use mat::Mat4;
pub use pick::{
    closest_point_on_line, intersect_triangle, pixel_to_ndc, ray_through_pixel, Ray, Viewport,
};
pub use quat::Quat;
pub use vec::{Vec2, Vec3, Vec4};

/// Smallest difference treated as zero when comparing floats in this crate.
pub const EPSILON: f32 = 1.0e-6;

/// Returns `true` when `a` and `b` differ by at most [`EPSILON`].
#[inline]
#[must_use]
pub fn approx_eq(a: f32, b: f32) -> bool {
    let d = a - b;
    let d = if d < 0.0 { -d } else { d };
    d <= EPSILON
}
