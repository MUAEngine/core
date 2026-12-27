// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The MUA Engine core runtime.
//!
//! # What is here
//!
//! - [`World`] — archetype entity storage. Entities sharing a component set
//!   share a table, and each component type is a contiguous column, so a query
//!   iterates a linear array rather than chasing pointers.
//! - [`Entity`] — a generational identity, not an object.
//! - [`JobPool`] — parallel execution over spans.
//! - [`Time`] — fixed-timestep accumulation, decoupling simulation rate from
//!   frame rate.
//!
//! # The shape of the thing
//!
//! Components are plain data. Systems are functions over spans of components.
//! There is no `GameObject`, no virtual `update()`, and no inheritance.
//! Polymorphism lives at subsystem seams and is resolved at compile time.
//!
//! ```
//! use mua_core::{Component, World};
//!
//! #[derive(Clone, Copy, Debug, Default, PartialEq)]
//! struct Position { x: f32, y: f32 }
//! impl Component for Position {}
//!
//! #[derive(Clone, Copy, Debug, Default, PartialEq)]
//! struct Velocity { x: f32, y: f32 }
//! impl Component for Velocity {}
//!
//! let mut world = World::new();
//! let e = world.spawn((Position { x: 0.0, y: 0.0 }, Velocity { x: 1.0, y: 2.0 }));
//!
//! // A system: a plain function over columns.
//! world.for_each_mut::<Position, Velocity>(|p, v| {
//!     p.x += v.x;
//!     p.y += v.y;
//! });
//!
//! assert_eq!(world.get::<Position>(e), Some(&Position { x: 1.0, y: 2.0 }));
//! ```

mod framegraph;
mod job;
mod time;
mod world;

pub use framegraph::{
    Access, CompiledGraph, FrameGraph, GraphError, PassBuilder, PassId, ResourceDesc, ResourceId,
};
pub use job::{JobPool, JobStats};
pub use time::{Time, TimeStep};
pub use world::{Component, Entity, World};
