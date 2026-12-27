// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Memory primitives for MUA Engine.
//!
//! Two things live here, and they exist for the same reason: the frame loop
//! must not allocate, and nothing must be reachable through a dangling pointer.
//!
//! - [`Arena`] — a bump allocator reserved once at startup and reset wholesale
//!   each frame. Per-frame scratch memory costs a pointer increment.
//! - [`HandleTable`] — generational handles. Invariant I3: sharing is by handle,
//!   never by pointer, and a stale handle resolves to `None` instead of reading
//!   freed memory.

mod arena;
mod handle;

pub use arena::{Arena, ArenaStats};
pub use handle::{Handle, HandleTable};
