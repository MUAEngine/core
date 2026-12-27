// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Compute for MUA Engine.
//!
//! A kernel is written once against [`ComputeDevice`] and runs on any backend.
//! Per [ADR-0010], the backends are CUDA (highest performance on Nvidia),
//! `OpenCL` (portable GPU), RHI compute shaders (wherever there is a graphics
//! device), and **CPU, which is always present**.
//!
//! # The CPU backend is the oracle, not a fallback
//!
//! Invariant I4 says no feature may exist on only one backend. The way that is
//! enforced rather than asserted: **every kernel has a CPU implementation, and
//! every GPU backend is tested against it.** "The particles look wrong on CUDA"
//! becomes a numeric comparison with a documented tolerance.
//!
//! A GPU kernel without a CPU equivalent does not merge. That is a real cost —
//! roughly double the work per kernel — accepted because the alternative is an
//! engine that only runs on one vendor's hardware.
//!
//! # Residency is declared once
//!
//! A [`Buffer`] says where it lives when it is created, not at each call site.
//! That removes a whole class of accidental transfer, and it is the
//! `PowerInfer` lesson: placement follows access frequency and should be a
//! property of the data.
//!
//! [ADR-0010]: https://github.com/MUAEngine/docs/blob/main/adr/0010-configurable-backend-matrix.md

mod cpu;
mod device;
mod kernels;

pub use cpu::CpuCompute;
pub use device::{Buffer, ComputeDevice, ComputeError, ComputeKind, Residency};
pub use kernels::{Particle, ParticleParams};
