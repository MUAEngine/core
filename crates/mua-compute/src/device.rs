// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The compute device abstraction.

use crate::kernels::{Particle, ParticleParams};

/// Which compute backend a device is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ComputeKind {
    /// The reference implementation. Always available, and the oracle every
    /// other backend is compared against.
    Cpu,
    /// CUDA. Highest performance on Nvidia hardware.
    Cuda,
    /// `OpenCL`. Portable across AMD, Intel and Nvidia.
    OpenCl,
    /// Compute shaders through the graphics device.
    Rhi,
}

impl ComputeKind {
    /// Short lowercase name, as used in feature flags and logs.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::OpenCl => "opencl",
            Self::Rhi => "rhi",
        }
    }
}

/// Where a buffer's memory lives.
///
/// Declared once at creation, not re-decided at each call site. Deciding it
/// per call is how engines end up copying the same data back and forth without
/// anyone noticing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// Host memory. The CPU reads and writes it directly.
    Host,
    /// Device memory. Reaching it from the host requires an explicit copy.
    Device,
    /// Device memory the host can also map. Convenient, slower to read from
    /// the device.
    HostVisibleDevice,
}

/// Something a compute call can fail with.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ComputeError {
    /// No compiled-in compute backend could be initialized.
    NoBackendAvailable {
        /// One line per candidate and why it was rejected.
        tried: Vec<String>,
    },
    /// An allocation failed.
    OutOfMemory {
        /// Bytes requested.
        bytes: usize,
    },
    /// A length or parameter was invalid.
    InvalidArgument {
        /// What was wrong, and what a valid value looks like.
        reason: String,
    },
    /// The backend does not support this operation.
    Unsupported {
        /// The operation.
        operation: String,
        /// The backend that lacks it.
        backend: &'static str,
    },
    /// The device failed.
    DeviceLost {
        /// What the driver reported.
        reason: String,
    },
}

impl std::fmt::Display for ComputeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoBackendAvailable { tried } => {
                write!(f, "no compute backend available")?;
                for t in tried {
                    write!(f, "\n  - {t}")?;
                }
                write!(f, "\nThe CPU backend is always available; use it for correctness.")
            }
            Self::OutOfMemory { bytes } => write!(
                f,
                "out of memory allocating {bytes} bytes. Reduce the workload \
                 or free earlier buffers."
            ),
            Self::InvalidArgument { reason } => write!(f, "invalid argument: {reason}"),
            Self::Unsupported { operation, backend } => write!(
                f,
                "the {backend} compute backend does not support {operation}. \
                 Every kernel has a CPU implementation; use that."
            ),
            Self::DeviceLost { reason } => write!(
                f,
                "compute device lost: {reason}. All buffers are invalid and the \
                 device must be recreated."
            ),
        }
    }
}

impl std::error::Error for ComputeError {}

/// A buffer on a compute device.
pub trait Buffer {
    /// Number of elements.
    fn len(&self) -> usize;
    /// `true` when empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Where the memory lives.
    fn residency(&self) -> Residency;
}

/// A device that can run the engine's kernels.
///
/// Generic over the backend at every call site (ADR-0009), so the CPU and CUDA
/// paths are the same source with no dispatch in either.
pub trait ComputeDevice: Sized {
    /// This backend's buffer type.
    type Buffer: Buffer;

    /// Which backend this is.
    fn kind(&self) -> ComputeKind;

    /// A human-readable description of the device, for logs.
    fn describe(&self) -> String;

    /// Allocates a particle buffer and uploads `data`.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::OutOfMemory`] when the allocation fails.
    fn upload_particles(
        &mut self,
        data: &[Particle],
        residency: Residency,
    ) -> Result<Self::Buffer, ComputeError>;

    /// Copies a buffer back to host memory.
    ///
    /// Stalls. For verification and readback, not the frame loop.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::DeviceLost`] if the copy fails.
    fn download_particles(&mut self, buffer: &Self::Buffer) -> Result<Vec<Particle>, ComputeError>;

    /// Advances every particle by `params.dt`.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidArgument`] for a non-finite timestep, or
    /// [`ComputeError::DeviceLost`] if the launch fails.
    fn integrate_particles(
        &mut self,
        buffer: &mut Self::Buffer,
        params: &ParticleParams,
    ) -> Result<(), ComputeError>;

    /// Blocks until all submitted work has completed.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::DeviceLost`] if the device failed.
    fn finish_blocking(&mut self) -> Result<(), ComputeError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_names_are_stable() {
        assert_eq!(ComputeKind::Cpu.name(), "cpu");
        assert_eq!(ComputeKind::Cuda.name(), "cuda");
    }

    #[test]
    fn unsupported_points_at_the_cpu_backend() {
        let e =
            ComputeError::Unsupported { operation: "fluid simulation".to_owned(), backend: "rhi" };
        assert!(e.to_string().contains("CPU implementation"), "{e}");
    }

    #[test]
    fn no_backend_lists_what_it_tried() {
        let e = ComputeError::NoBackendAvailable { tried: vec!["cuda: no driver".to_owned()] };
        assert!(e.to_string().contains("cuda: no driver"), "{e}");
    }
}
