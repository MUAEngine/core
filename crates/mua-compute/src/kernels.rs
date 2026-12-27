// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Kernel data, shared by every backend.
//!
//! These layouts are the contract between the Rust side and the CUDA side.
//! `#[repr(C)]` and asserted sizes, because the CUDA kernel declares the same
//! struct in its own header and a mismatch would silently corrupt every
//! particle.

use mua_math::Vec3;

/// One particle.
///
/// # Layout and access pattern
///
/// 32 bytes: position, velocity, life, and a size. Read and written in full
/// every step, so interleaved rather than columnar — the opposite of how
/// components are stored, because the access pattern is the opposite.
///
/// Four particles fit in two cache lines, and the size is a power of two, so
/// a CUDA warp's 32 lanes read exactly 1024 contiguous bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Particle {
    /// World position.
    pub position: Vec3,
    /// Velocity in units per second.
    pub velocity: Vec3,
    /// Seconds remaining. At or below zero the particle is dead.
    pub life: f32,
    /// Render size.
    pub size: f32,
}

/// What one integration step needs.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleParams {
    /// Timestep in seconds.
    pub dt: f32,
    /// Constant acceleration, usually gravity.
    pub gravity: Vec3,
    /// Velocity retained per second, in `[0, 1]`. 1.0 is no drag.
    pub damping: f32,
    /// Y below which a particle bounces.
    pub floor_y: f32,
    /// Fraction of speed kept through a bounce.
    pub restitution: f32,
}

impl Default for ParticleParams {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            damping: 0.99,
            floor_y: 0.0,
            restitution: 0.5,
        }
    }
}

impl ParticleParams {
    /// `true` when every field is usable.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.dt.is_finite()
            && self.dt >= 0.0
            && self.damping.is_finite()
            && (0.0..=1.0).contains(&self.damping)
            && self.restitution.is_finite()
            && self.restitution >= 0.0
            && self.floor_y.is_finite()
            && self.gravity.x.is_finite()
            && self.gravity.y.is_finite()
            && self.gravity.z.is_finite()
    }
}

/// Integrates one particle.
///
/// **This function is the specification.** The CUDA kernel reimplements it in
/// CUDA C, and the parity test asserts the two agree. If they diverge, this
/// one is right by definition and the kernel is wrong.
///
/// Semi-implicit Euler — velocity first, then position — because it is stable
/// under gravity where explicit Euler is not, and it is what a GPU kernel can
/// do in one pass with no extra storage.
#[inline]
#[must_use]
pub fn integrate_one(mut p: Particle, params: &ParticleParams) -> Particle {
    if p.life <= 0.0 {
        return p;
    }

    p.velocity += params.gravity * params.dt;
    // Damping is per second, applied per step.
    p.velocity *= params.damping;
    p.position += p.velocity * params.dt;

    if p.position.y < params.floor_y {
        p.position.y = params.floor_y;
        if p.velocity.y < 0.0 {
            p.velocity.y = -p.velocity.y * params.restitution;
        }
    }

    p.life -= params.dt;
    if p.life < 0.0 {
        p.life = 0.0;
    }
    p
}

// These sizes are the contract with the CUDA kernel's own struct declaration.
const _: () = assert!(std::mem::size_of::<Particle>() == 32);
const _: () = assert!(std::mem::size_of::<ParticleParams>() == 28);

#[cfg(test)]
mod tests {
    use super::*;

    fn particle(y: f32, vy: f32) -> Particle {
        Particle {
            position: Vec3::new(0.0, y, 0.0),
            velocity: Vec3::new(0.0, vy, 0.0),
            life: 10.0,
            size: 1.0,
        }
    }

    #[test]
    fn particle_layout_is_pinned() {
        // The CUDA kernel declares the same struct. A mismatch here would
        // silently corrupt every particle on the GPU.
        assert_eq!(std::mem::size_of::<Particle>(), 32);
        assert_eq!(std::mem::size_of::<ParticleParams>(), 28);
    }

    #[test]
    fn gravity_pulls_a_particle_down() {
        let p = integrate_one(particle(100.0, 0.0), &ParticleParams::default());
        assert!(p.velocity.y < 0.0, "velocity should be negative, got {}", p.velocity.y);
        assert!(p.position.y < 100.0);
    }

    #[test]
    fn a_particle_bounces_off_the_floor() {
        let params = ParticleParams { restitution: 0.5, ..Default::default() };
        let p = integrate_one(particle(0.01, -10.0), &params);
        assert!(p.position.y >= params.floor_y, "it fell through the floor: {}", p.position.y);
        assert!(p.velocity.y > 0.0, "it should be moving up after a bounce: {}", p.velocity.y);
    }

    #[test]
    fn restitution_zero_stops_a_bounce() {
        let params = ParticleParams { restitution: 0.0, ..Default::default() };
        let p = integrate_one(particle(0.01, -10.0), &params);
        assert!(p.velocity.y.abs() < 1e-5, "it should stop dead: {}", p.velocity.y);
    }

    #[test]
    fn a_dead_particle_is_untouched() {
        let mut p = particle(10.0, 5.0);
        p.life = 0.0;
        assert_eq!(integrate_one(p, &ParticleParams::default()), p);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn life_decreases_and_never_goes_negative() {
        let mut p = particle(10.0, 0.0);
        p.life = 0.01;
        let after = integrate_one(p, &ParticleParams::default());
        assert_eq!(after.life, 0.0, "life must clamp at zero, got {}", after.life);
    }

    #[test]
    fn damping_reduces_speed() {
        let params = ParticleParams { gravity: Vec3::ZERO, damping: 0.5, ..Default::default() };
        let p = integrate_one(particle(10.0, 10.0), &params);
        assert!((p.velocity.y - 5.0).abs() < 1e-4, "got {}", p.velocity.y);
    }

    #[test]
    fn a_zero_timestep_changes_nothing_but_life() {
        let params = ParticleParams { dt: 0.0, damping: 1.0, ..Default::default() };
        let before = particle(10.0, 3.0);
        let after = integrate_one(before, &params);
        assert_eq!(after.position, before.position);
        assert_eq!(after.velocity, before.velocity);
    }

    #[test]
    fn simulation_is_stable_over_many_steps() {
        // Semi-implicit Euler should settle, not explode. Explicit Euler would
        // gain energy on every bounce and diverge.
        let params = ParticleParams::default();
        let mut p = particle(50.0, 0.0);
        p.life = 1e9;
        for step in 0..100_000 {
            p = integrate_one(p, &params);
            assert!(p.position.y.is_finite(), "diverged at step {step}");
            assert!(p.position.y >= params.floor_y - 1e-3, "fell through at step {step}");
            assert!(p.position.y < 1000.0, "gained energy at step {step}: y={}", p.position.y);
        }
    }

    #[test]
    fn parameter_validation_catches_nonsense() {
        assert!(ParticleParams::default().is_valid());
        assert!(!ParticleParams { dt: f32::NAN, ..Default::default() }.is_valid());
        assert!(!ParticleParams { dt: -1.0, ..Default::default() }.is_valid());
        assert!(!ParticleParams { damping: 2.0, ..Default::default() }.is_valid());
        assert!(!ParticleParams { restitution: -1.0, ..Default::default() }.is_valid());
        assert!(!ParticleParams {
            gravity: mua_math::Vec3::new(f32::INFINITY, 0.0, 0.0),
            ..Default::default()
        }
        .is_valid());
    }
}
