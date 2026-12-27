// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The global registry: scopes, counters and per-frame aggregation.
//!
//! # Shape of the thing
//!
//! Hot path writes go to **thread-local** storage; nothing takes a lock while a
//! frame is running. The merge happens once, in [`end_frame`], on whichever
//! thread calls it.
//!
//! Names are `&'static str`. That is a deliberate restriction: a profiler that
//! accepts `String` invites `format!` on the hot path, and the formatting then
//! costs more than the thing being measured. A dynamic name is a sign the
//! scope wants to be a counter.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::histogram::Histogram;

/// Whether anything is recorded.
///
/// Checked with a relaxed load on every scope and counter write: this is the
/// one cost paid by a build that never turns profiling on.
static ENABLED: AtomicBool = AtomicBool::new(false);

/// Frames completed since the last [`reset`].
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// How many raw events each thread keeps for the trace, before dropping.
static EVENT_CAPACITY: AtomicU64 = AtomicU64::new(16_384);

/// When the process started measuring, so timestamps share an origin across
/// threads.
fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// One begin/end pair, as the trace writer wants it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Event {
    pub(crate) name: &'static str,
    pub(crate) start_nanos: u64,
    pub(crate) duration_nanos: u64,
    pub(crate) thread: u64,
    pub(crate) frame: u64,
}

/// Per-thread accumulation. Never locked, never shared.
struct Local {
    /// Completed scope timings for this frame, by name.
    scopes: HashMap<&'static str, Histogram>,
    /// Raw events for the trace, bounded.
    events: Vec<Event>,
    /// Events dropped because the ring was full.
    dropped: u64,
    /// Depth of currently open scopes, for the trace's nesting.
    depth: u32,
    /// A stable id for this thread.
    id: u64,
}

impl Local {
    fn new() -> Self {
        static NEXT_THREAD: AtomicU64 = AtomicU64::new(0);
        Self {
            scopes: HashMap::new(),
            events: Vec::new(),
            dropped: 0,
            depth: 0,
            id: NEXT_THREAD.fetch_add(1, Ordering::Relaxed),
        }
    }
}

thread_local! {
    static LOCAL: RefCell<Local> = RefCell::new(Local::new());
}

/// Threads register themselves here so [`end_frame`] can drain them.
///
/// A `Mutex` is fine: it is touched when a thread first records something and
/// once per frame at the merge, never inside a scope.
struct Shared {
    /// Merged scope statistics for the current frame.
    frame_scopes: HashMap<&'static str, Histogram>,
    /// Lifetime scope statistics, across every frame since the last reset.
    lifetime_scopes: HashMap<&'static str, Histogram>,
    /// Drained events, for the trace.
    events: Vec<Event>,
    /// Registered counters, in registration order.
    counters: Vec<(&'static str, &'static AtomicU64)>,
    /// Counter values at the start of the current frame, for per-frame deltas.
    counters_at_frame_start: Vec<u64>,
    /// How long each completed frame took.
    frame_times: Histogram,
    /// Events dropped, summed over threads.
    dropped: u64,
    /// When the current frame began.
    frame_started: Option<u64>,
}

fn shared() -> &'static Mutex<Shared> {
    static SHARED: OnceLock<Mutex<Shared>> = OnceLock::new();
    SHARED.get_or_init(|| {
        Mutex::new(Shared {
            frame_scopes: HashMap::new(),
            lifetime_scopes: HashMap::new(),
            events: Vec::new(),
            counters: Vec::new(),
            counters_at_frame_start: Vec::new(),
            frame_times: Histogram::new(),
            dropped: 0,
            frame_started: None,
        })
    })
}

/// Locks the shared state, recovering from a poisoned mutex.
///
/// A panic in a profiled scope should not take the profiler down with it; the
/// data may be a frame stale and that is strictly better than every later call
/// failing.
fn lock() -> std::sync::MutexGuard<'static, Shared> {
    shared().lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Turns recording on or off.
///
/// Off is the default, so a shipped build pays one relaxed atomic load per
/// scope and nothing else.
pub fn set_enabled(enabled: bool) {
    let _ = epoch();
    ENABLED.store(enabled, Ordering::Relaxed);
}

/// `true` when recording.
#[must_use]
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Sets how many raw trace events each thread keeps per frame.
///
/// Beyond this, events are dropped and counted. Scope *statistics* are
/// unaffected — they are aggregated, not stored — so a small capacity costs
/// trace detail and never costs a measurement.
pub fn set_event_capacity(events: usize) {
    EVENT_CAPACITY.store(events as u64, Ordering::Relaxed);
}

/// Frames completed since the last [`reset`].
#[must_use]
pub fn frame_count() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// An open timing scope. Ends when dropped.
///
/// Holds no allocation and no lock — just a name and a start time.
#[must_use = "a scope ends when it is dropped, so dropping it immediately measures nothing"]
pub struct Scope {
    name: &'static str,
    start: Option<Instant>,
}

impl Drop for Scope {
    fn drop(&mut self) {
        let Some(start) = self.start else {
            return;
        };
        let duration = start.elapsed();
        let start_nanos = start.saturating_duration_since(epoch()).as_nanos() as u64;
        record_scope(self.name, start_nanos, duration.as_nanos() as u64);
    }
}

/// Begins a timing scope that ends when the returned guard drops.
///
/// ```
/// # use mua_profile as profile;
/// # profile::set_enabled(true);
/// let _scope = profile::scope("physics.step");
/// # drop(_scope);
/// # profile::reset();
/// ```
pub fn scope(name: &'static str) -> Scope {
    if is_enabled() {
        Scope { name, start: Some(Instant::now()) }
    } else {
        Scope { name, start: None }
    }
}

/// Records a timing measured elsewhere — a GPU query, a job that ran on
/// another thread, a duration read from a driver.
pub fn record(name: &'static str, nanos: u64) {
    if !is_enabled() {
        return;
    }
    let now = Instant::now().saturating_duration_since(epoch()).as_nanos() as u64;
    record_scope(name, now.saturating_sub(nanos), nanos);
}

fn record_scope(name: &'static str, start_nanos: u64, duration_nanos: u64) {
    let frame = FRAMES.load(Ordering::Relaxed);
    let capacity = EVENT_CAPACITY.load(Ordering::Relaxed) as usize;
    LOCAL.with(|local| {
        let Ok(mut local) = local.try_borrow_mut() else {
            // Recording from inside a `Drop` that ran during another record.
            // Dropping the sample is the only safe answer and it cannot happen
            // in normal use.
            return;
        };
        local.scopes.entry(name).or_default().record(duration_nanos);
        let thread = local.id;
        if local.events.len() < capacity {
            local.events.push(Event { name, start_nanos, duration_nanos, thread, frame });
        } else {
            // Dropped rather than grown: a profiler that allocates mid-frame
            // causes the stall it is measuring.
            local.dropped += 1;
        }
    });
}

/// A named counter.
///
/// Registered once and updated with a relaxed atomic add, so the hot path is a
/// single instruction and no name lookup.
#[derive(Clone, Copy, Debug)]
pub struct Counter {
    slot: &'static AtomicU64,
}

impl Counter {
    /// Adds to the counter.
    pub fn add(self, amount: u64) {
        if is_enabled() {
            self.slot.fetch_add(amount, Ordering::Relaxed);
        }
    }

    /// Sets the counter — for a gauge rather than a tally.
    pub fn set(self, value: u64) {
        if is_enabled() {
            self.slot.store(value, Ordering::Relaxed);
        }
    }

    /// Reads the counter.
    #[must_use]
    pub fn get(self) -> u64 {
        self.slot.load(Ordering::Relaxed)
    }
}

/// Registers, or looks up, a counter by name.
///
/// Call it once and keep the handle: this takes a lock and a map lookup, and
/// the handle does not.
#[must_use]
pub fn counter(name: &'static str) -> Counter {
    let mut shared = lock();
    if let Some((_, slot)) = shared.counters.iter().find(|(n, _)| *n == name) {
        return Counter { slot };
    }
    // Leaked on purpose: a counter lives for the life of the process, and a
    // `&'static` is what lets the handle be `Copy` and lock-free.
    let slot: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
    shared.counters.push((name, slot));
    shared.counters_at_frame_start.push(0);
    Counter { slot }
}

/// Every counter and its current value, in registration order.
#[must_use]
pub fn counters() -> Vec<(&'static str, u64)> {
    lock().counters.iter().map(|(name, slot)| (*name, slot.load(Ordering::Relaxed))).collect()
}

/// The distribution of completed frame times.
#[must_use]
pub fn frame_times() -> Histogram {
    lock().frame_times.clone()
}

/// Marks the start of a frame.
pub fn begin_frame() {
    let now = Instant::now().saturating_duration_since(epoch()).as_nanos() as u64;
    let mut shared = lock();
    shared.frame_started = Some(now);
    shared.frame_scopes.clear();
    let snapshot: Vec<u64> =
        shared.counters.iter().map(|(_, slot)| slot.load(Ordering::Relaxed)).collect();
    shared.counters_at_frame_start = snapshot;
}

/// Ends the frame and returns what happened in it.
///
/// This is where per-thread data is merged, and the only place a lock is held
/// for more than a moment.
pub fn end_frame() -> FrameReport {
    let now = Instant::now().saturating_duration_since(epoch()).as_nanos() as u64;

    // Drain this thread first, then every other thread's data is drained when
    // it next records — which is why `scopes` is merged rather than replaced.
    let (local_scopes, local_events, dropped) = LOCAL.with(|local| {
        let mut local = local.borrow_mut();
        let scopes = std::mem::take(&mut local.scopes);
        let events = std::mem::take(&mut local.events);
        let dropped = std::mem::take(&mut local.dropped);
        (scopes, events, dropped)
    });

    let mut shared = lock();
    for (name, histogram) in local_scopes {
        shared.frame_scopes.entry(name).or_default().merge(&histogram);
        shared.lifetime_scopes.entry(name).or_default().merge(&histogram);
    }
    shared.events.extend(local_events);
    shared.dropped += dropped;

    let duration = shared.frame_started.map_or(0, |start| now.saturating_sub(start));
    if shared.frame_started.is_some() {
        shared.frame_times.record(duration);
    }
    shared.frame_started = None;

    // Sorted, so a report never depends on hash iteration order (NFR-06) and
    // two runs of the same scene produce comparable output.
    let mut scopes: Vec<ScopeStat> = shared
        .frame_scopes
        .iter()
        .map(|(name, histogram)| ScopeStat { name, histogram: histogram.clone() })
        .collect();
    scopes.sort_by(|a, b| {
        b.histogram.total_nanos().cmp(&a.histogram.total_nanos()).then(a.name.cmp(b.name))
    });

    let counters: Vec<(&'static str, u64)> = shared
        .counters
        .iter()
        .zip(shared.counters_at_frame_start.iter())
        .map(|((name, slot), before)| (*name, slot.load(Ordering::Relaxed).saturating_sub(*before)))
        .collect();

    let frame = FRAMES.fetch_add(1, Ordering::Relaxed);
    FrameReport {
        frame,
        duration_nanos: duration,
        scopes,
        counters,
        dropped_events: shared.dropped,
    }
}

/// Forgets every measurement, counter value and frame.
pub fn reset() {
    LOCAL.with(|local| {
        let mut local = local.borrow_mut();
        local.scopes.clear();
        local.events.clear();
        local.dropped = 0;
        local.depth = 0;
    });
    let mut shared = lock();
    shared.frame_scopes.clear();
    shared.lifetime_scopes.clear();
    shared.events.clear();
    shared.frame_times.clear();
    shared.dropped = 0;
    shared.frame_started = None;
    for (_, slot) in &shared.counters {
        slot.store(0, Ordering::Relaxed);
    }
    shared.counters_at_frame_start.iter_mut().for_each(|v| *v = 0);
    FRAMES.store(0, Ordering::Relaxed);
}

/// What one scope did.
#[derive(Clone, Debug)]
pub struct ScopeStat {
    /// The scope's name.
    pub name: &'static str,
    /// Its distribution of durations.
    pub histogram: Histogram,
}

/// What happened in one frame.
#[derive(Clone, Debug)]
pub struct FrameReport {
    /// Which frame this was, counting from the last [`reset`].
    pub frame: u64,
    /// How long it took, wall clock.
    pub duration_nanos: u64,
    /// Scopes, **heaviest first** — the order anyone reading a profile wants.
    pub scopes: Vec<ScopeStat>,
    /// Counters, as the change over this frame rather than the lifetime total.
    pub counters: Vec<(&'static str, u64)>,
    /// Trace events dropped because a thread's ring was full.
    pub dropped_events: u64,
}

impl FrameReport {
    /// A scope's statistics by name.
    #[must_use]
    pub fn scope(&self, name: &str) -> Option<&ScopeStat> {
        self.scopes.iter().find(|s| s.name == name)
    }

    /// A counter's change over this frame.
    #[must_use]
    pub fn counter(&self, name: &str) -> Option<u64> {
        self.counters.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
    }

    /// The frame time in milliseconds.
    #[must_use]
    pub fn duration_millis(&self) -> f64 {
        self.duration_nanos as f64 / 1.0e6
    }

    /// A one-screen summary, heaviest scopes first.
    ///
    /// Deliberately plain text: it goes in a log, a terminal and a bug report,
    /// and all three want to be greppable.
    #[must_use]
    pub fn summary(&self, max_scopes: usize) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let _ = writeln!(out, "frame {} — {:.3} ms", self.frame, self.duration_millis());
        for stat in self.scopes.iter().take(max_scopes) {
            let h = &stat.histogram;
            let share = if self.duration_nanos > 0 {
                h.total_nanos() as f64 / self.duration_nanos as f64 * 100.0
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "  {:<28} {:>8.3} ms  {:>5.1}%  x{:<6} max {:>8.3} ms",
                stat.name,
                h.total_nanos() as f64 / 1.0e6,
                share,
                h.count(),
                h.max() as f64 / 1.0e6
            );
        }
        for (name, value) in &self.counters {
            if *value > 0 {
                let _ = writeln!(out, "  {name:<28} {value}");
            }
        }
        if self.dropped_events > 0 {
            let _ = writeln!(out, "  (dropped {} trace events)", self.dropped_events);
        }
        out
    }
}

/// Drains the recorded trace events. Internal to the trace writer.
pub(crate) fn take_events() -> Vec<Event> {
    std::mem::take(&mut lock().events)
}
