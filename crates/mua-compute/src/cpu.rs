// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The CPU compute backend.

use mua_core::JobPool;

use crate::device::{Buffer, ComputeDevice, ComputeError, ComputeKind, Residency};
use crate::kernels::{integrate_one, Particle, ParticleParams};

/// A buffer in host memory.
#[derive(Clone, Debug)]
pub struct CpuBuffer {
    data: Vec<Particle>,
}

impl CpuBuffer {
    /// The particles.
    #[must_use]
    pub fn data(&self) -> &[Particle] {
        &self.data
    }
}

impl Buffer for CpuBuffer {
    fn len(&self) -> usize {
        self.data.len()
    }
    fn residency(&self) -> Residency {
        Residency::Host
    }
}

/// The CPU compute backend.
///
/// Always constructible. It is the oracle every GPU backend is checked
/// against, and the reason invariant I4 is enforceable rather than merely
/// asserted.
#[derive(Debug)]
pub struct CpuCompute {
    pool: JobPool,
    dispatches: u64,
}

impl Default for CpuCompute {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuCompute {
    /// A device using one worker per core, less one for the main thread.
    #[must_use]
    pub fn new() -> Self {
        Self { pool: JobPool::with_available_parallelism(), dispatches: 0 }
    }

    /// A device with a fixed worker count. Useful for determinism tests.
    #[must_use]
    pub fn with_workers(workers: usize) -> Self {
        Self { pool: JobPool::new(workers), dispatches: 0 }
    }

    /// Kernel launches served.
    #[inline]
    #[must_use]
    pub const fn dispatches(&self) -> u64 {
        self.dispatches
    }
}

impl ComputeDevice for CpuCompute {
    type Buffer = CpuBuffer;

    fn kind(&self) -> ComputeKind {
        ComputeKind::Cpu
    }

    fn describe(&self) -> String {
        format!("cpu reference ({} workers)", self.pool.workers())
    }

    fn upload_particles(
        &mut self,
        data: &[Particle],
        _residency: Residency,
    ) -> Result<Self::Buffer, ComputeError> {
        // Residency is ignored here: there is only host memory. Reporting
        // `Host` from the buffer rather than echoing the request keeps a
        // caller from believing it has device memory when it does not.
        Ok(CpuBuffer { data: data.to_vec() })
    }

    fn download_particles(&mut self, buffer: &Self::Buffer) -> Result<Vec<Particle>, ComputeError> {
        Ok(buffer.data.clone())
    }

    fn integrate_particles(
        &mut self,
        buffer: &mut Self::Buffer,
        params: &ParticleParams,
    ) -> Result<(), ComputeError> {
        if !params.is_valid() {
            return Err(ComputeError::InvalidArgument {
                reason: format!(
                    "dt={}, damping={}, restitution={} — dt must be finite and \
                     non-negative, damping in [0,1], restitution non-negative",
                    params.dt, params.damping, params.restitution
                ),
            });
        }
        self.dispatches += 1;
        let p = *params;
        self.pool.parallel_for_mut(&mut buffer.data, 4096, move |chunk| {
            for particle in chunk.iter_mut() {
                *particle = integrate_one(*particle, &p);
            }
        });
        Ok(())
    }

    fn finish_blocking(&mut self) -> Result<(), ComputeError> {
        // Everything here is synchronous.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mua_math::Vec3;

    fn particles(n: usize) -> Vec<Particle> {
        (0..n)
            .map(|i| {
                let f = i as f32;
                Particle {
                    position: Vec3::new((f * 0.1).sin() * 10.0, 20.0 + (f * 0.07).cos() * 5.0, 0.0),
                    velocity: Vec3::new((f * 0.3).cos(), 0.0, (f * 0.2).sin()),
                    life: 5.0 + (f * 0.01).sin().abs(),
                    size: 1.0,
                }
            })
            .collect()
    }

    #[test]
    fn upload_and_download_round_trip() {
        let mut d = CpuCompute::new();
        let input = particles(100);
        let buf = d.upload_particles(&input, Residency::Host).unwrap();
        assert_eq!(buf.len(), 100);
        assert_eq!(d.download_particles(&buf).unwrap(), input);
    }

    #[test]
    fn integration_matches_the_scalar_specification() {
        // The parallel path must agree exactly with integrate_one, which is
        // the specification every backend is held to.
        let mut d = CpuCompute::new();
        let input = particles(10_000);
        let params = ParticleParams::default();

        let mut buf = d.upload_particles(&input, Residency::Host).unwrap();
        d.integrate_particles(&mut buf, &params).unwrap();
        let got = d.download_particles(&buf).unwrap();

        let want: Vec<Particle> = input.iter().map(|&p| integrate_one(p, &params)).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn worker_count_does_not_change_the_result() {
        // Parallelism must not alter numerics, or a frame becomes
        // irreproducible across machines with different core counts.
        let input = particles(5_000);
        let params = ParticleParams::default();

        let run = |workers: usize| {
            let mut d = CpuCompute::with_workers(workers);
            let mut buf = d.upload_particles(&input, Residency::Host).unwrap();
            for _ in 0..10 {
                d.integrate_particles(&mut buf, &params).unwrap();
            }
            d.download_particles(&buf).unwrap()
        };
        assert_eq!(run(1), run(8), "results differ between 1 and 8 workers");
        assert_eq!(run(1), run(3));
    }

    #[test]
    fn invalid_parameters_are_rejected_with_a_useful_message() {
        let mut d = CpuCompute::new();
        let mut buf = d.upload_particles(&particles(10), Residency::Host).unwrap();
        let bad = ParticleParams { dt: f32::NAN, ..Default::default() };
        let e = d.integrate_particles(&mut buf, &bad).unwrap_err();
        assert!(e.to_string().contains("dt must be finite"), "{e}");
    }

    #[test]
    fn an_empty_buffer_integrates_without_incident() {
        let mut d = CpuCompute::new();
        let mut buf = d.upload_particles(&[], Residency::Host).unwrap();
        assert!(buf.is_empty());
        d.integrate_particles(&mut buf, &ParticleParams::default()).unwrap();
        assert!(d.download_particles(&buf).unwrap().is_empty());
    }

    #[test]
    fn the_device_reports_itself_honestly() {
        let d = CpuCompute::new();
        assert_eq!(d.kind(), ComputeKind::Cpu);
        assert!(d.describe().contains("cpu"));
        // Residency is a request the CPU backend cannot honour, and the buffer
        // says so rather than echoing it back.
        let mut d = CpuCompute::new();
        let buf = d.upload_particles(&particles(4), Residency::Device).unwrap();
        assert_eq!(buf.residency(), Residency::Host, "it must not claim device memory");
    }

    #[test]
    fn a_long_simulation_stays_finite() {
        let mut d = CpuCompute::new();
        let mut buf = d.upload_particles(&particles(1_000), Residency::Host).unwrap();
        let params = ParticleParams::default();
        for _ in 0..1_000 {
            d.integrate_particles(&mut buf, &params).unwrap();
        }
        let out = d.download_particles(&buf).unwrap();
        assert!(out.iter().all(|p| p.position.y.is_finite()), "the simulation diverged");
        assert!(out.iter().all(|p| p.position.y >= params.floor_y - 1e-2));
        assert_eq!(d.dispatches(), 1_000);
    }
}
