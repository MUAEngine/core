// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Turning a point on the screen into a ray in the world.
//!
//! This is the light-gun primitive. A player clicks at a pixel; the game needs
//! to know what is under it, and the answer is a ray to hand to
//! `mua_physics::World::raycast`.
//!
//! Kept in the math crate rather than in physics or render because it is
//! nothing but matrix arithmetic, and both of those would otherwise have to
//! agree on it separately — which is exactly how two subsystems end up
//! disagreeing about where the crosshair points.

use crate::{Mat4, Vec3};

/// A ray in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// Where it starts.
    pub origin: Vec3,
    /// Unit direction.
    pub direction: Vec3,
}

impl Ray {
    /// The point `t` units along the ray.
    #[inline]
    #[must_use]
    pub fn at(self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }
}

/// The screen rectangle a projection was made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Viewport {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl Viewport {
    /// A viewport of this size.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

/// Converts a pixel to normalized device coordinates.
///
/// Pixels are **top-left origin**, which is what every windowing system
/// reports and what this engine's framebuffers use; NDC is Y-up. The flip is
/// here, once, rather than in each caller — a sign error in it points the
/// crosshair at the mirror image of what the player aimed at, which looks like
/// a physics bug and is not one.
#[must_use]
pub fn pixel_to_ndc(x: f32, y: f32, viewport: Viewport) -> (f32, f32) {
    let w = viewport.width.max(1) as f32;
    let h = viewport.height.max(1) as f32;
    // The half-pixel offset puts the coordinate at the *centre* of the pixel.
    let ndc_x = ((x + 0.5) / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((y + 0.5) / h) * 2.0;
    (ndc_x, ndc_y)
}

/// Builds a world-space ray through a pixel.
///
/// `view_projection` is the same matrix the scene was drawn with. Depth is
/// taken in `[0, 1]`, the engine's convention
/// ([ADR-0010](https://github.com/MUAEngine/docs/blob/main/adr/0010-configurable-backend-matrix.md)
/// adopted Vulkan's), so the near plane is 0 and the far plane is 1.
///
/// Returns `None` when the matrix cannot be inverted — a camera with a
/// zero-width viewport, or a projection built from a `NaN`.
#[must_use]
pub fn ray_through_pixel(
    view_projection: &Mat4,
    x: f32,
    y: f32,
    viewport: Viewport,
) -> Option<Ray> {
    let inverse = view_projection.inverse()?;
    let (ndc_x, ndc_y) = pixel_to_ndc(x, y, viewport);

    // Unprojecting two points rather than one point and a direction: the
    // direction is not a vector under a projective transform, so transforming
    // it as one gives an answer that looks right near the centre of the screen
    // and is wrong at the edges.
    let near = unproject(&inverse, ndc_x, ndc_y, 0.0)?;
    let far = unproject(&inverse, ndc_x, ndc_y, 1.0)?;

    let delta = far - near;
    if delta.length_squared() < 1.0e-20 {
        return None;
    }
    Some(Ray { origin: near, direction: delta.normalize() })
}

/// Unprojects one NDC point through an already-inverted matrix.
fn unproject(inverse: &Mat4, x: f32, y: f32, z: f32) -> Option<Vec3> {
    let clip = inverse.mul_vec4(crate::Vec4::new(x, y, z, 1.0));
    if clip.w.abs() < 1.0e-20 || !clip.w.is_finite() {
        return None;
    }
    let inv_w = 1.0 / clip.w;
    Some(Vec3::new(clip.x * inv_w, clip.y * inv_w, clip.z * inv_w))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> (Mat4, Viewport) {
        let viewport = Viewport::new(800, 600);
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(
            std::f32::consts::FRAC_PI_4,
            viewport.width as f32 / viewport.height as f32,
            0.1,
            100.0,
        );
        (proj.mul_mat4(&view), viewport)
    }

    #[test]
    fn the_centre_of_the_screen_looks_where_the_camera_does() {
        let (vp, viewport) = camera();
        let ray = ray_through_pixel(&vp, 399.5, 299.5, viewport).expect("a ray");
        // The camera is at +Z looking at the origin, so the centre ray goes -Z.
        assert!((ray.direction.z + 1.0).abs() < 1.0e-3, "{:?}", ray.direction);
        assert!(ray.direction.x.abs() < 1.0e-3 && ray.direction.y.abs() < 1.0e-3);
        // And it starts at the near plane, not at the camera.
        assert!((ray.origin.z - 9.9).abs() < 0.05, "{:?}", ray.origin);
    }

    #[test]
    fn a_ray_through_a_pixel_hits_what_is_drawn_there() {
        // The round trip that matters: project a known world point, then shoot
        // a ray through the pixel it landed on and check the ray passes through
        // it. This is the whole light-gun contract.
        let (vp, viewport) = camera();
        for target in
            [Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 1.0, -3.0), Vec3::new(-4.0, -2.5, 1.0)]
        {
            let clip = vp.mul_vec4(target.extend(1.0));
            let ndc = Vec3::new(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w);
            let px = (ndc.x * 0.5 + 0.5) * viewport.width as f32 - 0.5;
            let py = (1.0 - (ndc.y * 0.5 + 0.5)) * viewport.height as f32 - 0.5;

            let ray = ray_through_pixel(&vp, px, py, viewport).expect("a ray");
            // Distance from the target to the ray.
            let to_target = target - ray.origin;
            let along = to_target.dot(ray.direction);
            let closest = ray.at(along);
            assert!(
                (closest - target).length() < 1.0e-2,
                "{target:?} projected to ({px:.1}, {py:.1}) and the ray missed by {}",
                (closest - target).length()
            );
        }
    }

    #[test]
    fn the_top_of_the_screen_points_up_not_down() {
        // The flip that, got wrong, points the crosshair at the mirror image of
        // what the player aimed at — and looks like a physics bug.
        let (vp, viewport) = camera();
        let top = ray_through_pixel(&vp, 400.0, 10.0, viewport).expect("a ray");
        let bottom = ray_through_pixel(&vp, 400.0, 590.0, viewport).expect("a ray");
        assert!(top.direction.y > 0.0, "the top of the screen is +Y: {:?}", top.direction);
        assert!(bottom.direction.y < 0.0, "{:?}", bottom.direction);

        let left = ray_through_pixel(&vp, 10.0, 300.0, viewport).expect("a ray");
        let right = ray_through_pixel(&vp, 790.0, 300.0, viewport).expect("a ray");
        assert!(left.direction.x < 0.0, "{:?}", left.direction);
        assert!(right.direction.x > 0.0, "{:?}", right.direction);
    }

    #[test]
    fn pixels_map_to_the_centre_of_themselves() {
        let viewport = Viewport::new(4, 2);
        // Pixel 0 of 4 spans NDC -1..-0.5, so its centre is -0.75.
        let (x, y) = pixel_to_ndc(0.0, 0.0, viewport);
        assert!((x + 0.75).abs() < 1.0e-6, "{x}");
        assert!((y - 0.5).abs() < 1.0e-6, "{y}");
        let (x, _) = pixel_to_ndc(3.0, 0.0, viewport);
        assert!((x - 0.75).abs() < 1.0e-6, "{x}");
    }

    #[test]
    fn a_zero_sized_viewport_does_not_divide_by_zero() {
        let (vp, _) = camera();
        let ray = ray_through_pixel(&vp, 0.0, 0.0, Viewport::new(0, 0));
        assert!(ray.is_some_and(|r| r.direction.x.is_finite()));
    }

    #[test]
    fn a_singular_matrix_yields_no_ray_rather_than_nan() {
        let singular = Mat4::from_scale(Vec3::new(1.0, 1.0, 0.0));
        assert!(ray_through_pixel(&singular, 10.0, 10.0, Viewport::new(100, 100)).is_none());
    }

    #[test]
    fn an_orthographic_camera_gives_parallel_rays() {
        // Under an orthographic projection every ray points the same way and
        // only the origin moves — which is the test that the direction is not
        // being transformed as a vector.
        let viewport = Viewport::new(100, 100);
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::orthographic_rh(-10.0, 10.0, -10.0, 10.0, 0.1, 100.0);
        let vp = proj.mul_mat4(&view);

        let a = ray_through_pixel(&vp, 10.0, 10.0, viewport).expect("a ray");
        let b = ray_through_pixel(&vp, 90.0, 90.0, viewport).expect("a ray");
        assert!(
            (a.direction - b.direction).length() < 1.0e-4,
            "{:?} {:?}",
            a.direction,
            b.direction
        );
        assert!((a.origin - b.origin).length() > 1.0, "but the origins differ");
    }
}
