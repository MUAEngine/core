// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Profiling, counters and frame analytics.
//!
//! # Why this exists before it is needed
//!
//! Performance work without measurement is guessing, and the measurements have
//! to be *there* when the question comes up. Retrofitting a profiler into a
//! grown engine means instrumenting a hundred call sites at the moment you are
//! least able to afford the churn — and until then every performance question
//! is answered with an opinion.
//!
//! This crate is three things that belong together:
//!
//! | Part | Answers |
//! |------|---------|
//! | **Scopes** | where the frame went |
//! | **Counters** | how much of everything there was — draw calls, entities, bytes |
//! | **Frame analytics** | whether it is getting worse, and at which percentile |
//!
//! # The 1% low is the number
//!
//! A mean frame time of 14 ms sounds fine and can contain a 60 ms stall every
//! second, which is the one a player feels. Every timing here keeps a
//! [`Histogram`], so percentiles are available rather than inferred.
//!
//! # Cost when it is off
//!
//! One relaxed atomic load. `scope` returns immediately and its guard does
//! nothing. Nothing allocates, nothing locks, and no string is formatted.
//!
//! # Cost when it is on
//!
//! A timestamp, a lookup in a thread-local vector, and a push into a
//! preallocated ring. **It never allocates during a frame after the first**,
//! and when the ring is full it drops events and counts the drops rather than
//! growing — a profiler that causes the stall it is measuring is worse than no
//! profiler.
//!
//! ```
//! use mua_profile as profile;
//!
//! profile::set_enabled(true);
//! profile::begin_frame();
//!
//! let draw_calls = profile::counter("render.draw_calls");
//! {
//!     let _scope = profile::scope("render");
//!     draw_calls.add(12);
//! }
//!
//! let report = profile::end_frame();
//! assert_eq!(report.counter("render.draw_calls"), Some(12));
//! assert!(report.scope("render").is_some());
//! # profile::reset();
//! ```

mod histogram;
mod registry;
mod trace;

pub use histogram::Histogram;
pub use registry::{
    begin_frame, counter, counters, end_frame, frame_count, frame_times, is_enabled, record, reset,
    scope, set_enabled, set_event_capacity, Counter, FrameReport, Scope, ScopeStat,
};
pub use trace::{write_chrome_trace, ChromeTrace};
