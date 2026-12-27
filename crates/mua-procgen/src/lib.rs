// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Procedural generation for MUA Engine.
//!
//! MUA Engine is a **programming-first** engine: content is expected to be
//! produced by code, not only imported from an authoring tool. This crate is
//! part of the core runtime rather than an optional extension, because that
//! claim has to be backed by something.
//!
//! # The property everything here guarantees: determinism
//!
//! Every generator in this crate is a **pure function of its seed and
//! parameters**. The same seed produces bit-identical output on every run, on
//! every thread, and on every tier-1 platform. Nothing reads the clock, the
//! thread id, or the address of anything.
//!
//! That is not a nicety. It is what makes procedural content usable at all:
//!
//! - A world can be stored as a seed instead of as gigabytes of geometry.
//! - A bug is reproducible from the seed that produced it.
//! - Chunks can be generated out of order, in parallel, and still agree at
//!   their shared edges.
//! - Replay (NFR-06) survives procedural content.
//!
//! Determinism is verified, not assumed: the test suite asserts exact output
//! values and cross-checks that parallel generation matches sequential.
//!
//! # What is here
//!
//! | Module | What |
//! |--------|------|
//! | [`Rng`] | PCG32 — deterministic, seekable, splittable |
//! | [`noise`] | Value noise and fractal Brownian motion, 1D to 3D |
//! | [`mesh`] | [`MeshBuilder`] plus primitive and terrain generators |
//!
//! # Example
//!
//! ```
//! use mua_procgen::{mesh, noise::Fbm, Rng};
//!
//! // Same seed, same world. Always.
//! let terrain = mesh::terrain_grid(32, 32, 1.0, &Fbm::new(0x00C0_FFEE), 4.0);
//! let again   = mesh::terrain_grid(32, 32, 1.0, &Fbm::new(0x00C0_FFEE), 4.0);
//! assert_eq!(terrain.positions, again.positions);
//!
//! let mut rng = Rng::new(42);
//! assert_eq!(Rng::new(42).next_u32(), rng.next_u32());
//! ```

pub mod mesh;
pub mod noise;
mod rng;

pub use mesh::{Mesh, MeshBuilder};
pub use noise::Fbm;
pub use rng::Rng;
