// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The profiler end to end.
//!
//! These serialize, because the registry is process-global by design — a
//! profiler each subsystem has to be *handed* is a profiler half the
//! subsystems do not get. The lock is the honest cost of that, and it is paid
//! here rather than hidden behind flaky tests.

use std::sync::{Mutex, MutexGuard};

use mua_profile as profile;

static EXCLUSIVE: Mutex<()> = Mutex::new(());

fn session() -> MutexGuard<'static, ()> {
    let guard = EXCLUSIVE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    profile::reset();
    profile::set_enabled(true);
    guard
}

#[test]
fn a_scope_is_measured_and_attributed_to_its_name() {
    let _guard = session();
    profile::begin_frame();
    {
        let _scope = profile::scope("work");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let report = profile::end_frame();

    let stat = report.scope("work").expect("the scope should be in the report");
    assert_eq!(stat.histogram.count(), 1);
    assert!(stat.histogram.max() >= 1_000_000, "it slept 2 ms: {:?}", stat.histogram);
    profile::set_enabled(false);
}

#[test]
fn the_same_scope_entered_many_times_aggregates() {
    let _guard = session();
    profile::begin_frame();
    for _ in 0..100 {
        let _scope = profile::scope("inner");
    }
    let report = profile::end_frame();
    assert_eq!(report.scope("inner").expect("present").histogram.count(), 100);
    profile::set_enabled(false);
}

#[test]
fn scopes_come_back_heaviest_first() {
    // The order anyone reading a profile wants, and the reason the report
    // sorts rather than leaving it to the caller.
    let _guard = session();
    profile::begin_frame();
    {
        let _s = profile::scope("slow");
        std::thread::sleep(std::time::Duration::from_millis(3));
    }
    {
        let _s = profile::scope("fast");
    }
    let report = profile::end_frame();
    assert_eq!(report.scopes[0].name, "slow", "{:?}", report.scopes);
    profile::set_enabled(false);
}

#[test]
fn nothing_is_recorded_while_disabled() {
    let _guard = session();
    profile::set_enabled(false);
    profile::begin_frame();
    {
        let _scope = profile::scope("ignored");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let count = profile::counter("ignored.counter");
    count.add(5);
    let report = profile::end_frame();

    assert!(report.scope("ignored").is_none(), "a disabled profiler records nothing");
    assert_eq!(count.get(), 0);
}

#[test]
fn a_counter_reports_its_change_over_the_frame_not_its_lifetime_total() {
    // The per-frame delta is what a budget is written against. A lifetime
    // total grows forever and says nothing about this frame.
    let _guard = session();
    let draws = profile::counter("render.draw_calls");

    profile::begin_frame();
    draws.add(10);
    let first = profile::end_frame();
    assert_eq!(first.counter("render.draw_calls"), Some(10));

    profile::begin_frame();
    draws.add(3);
    let second = profile::end_frame();
    assert_eq!(second.counter("render.draw_calls"), Some(3), "the delta, not 13");
    assert_eq!(draws.get(), 13, "the lifetime total is still there if you want it");
    profile::set_enabled(false);
}

#[test]
fn a_counter_can_be_a_gauge() {
    let _guard = session();
    let entities = profile::counter("world.entities");
    profile::begin_frame();
    entities.set(5_000);
    let report = profile::end_frame();
    assert_eq!(report.counter("world.entities"), Some(5_000));
    profile::set_enabled(false);
}

#[test]
fn asking_for_the_same_counter_twice_gives_the_same_counter() {
    // Otherwise two subsystems that agree on a name silently keep separate
    // tallies, and the number in the report is whichever looked last.
    let _guard = session();
    let a = profile::counter("shared.count");
    let b = profile::counter("shared.count");
    a.add(2);
    b.add(3);
    assert_eq!(a.get(), 5);
    assert_eq!(b.get(), 5);
    profile::set_enabled(false);
}

#[test]
fn frame_times_accumulate_into_a_distribution() {
    // The 1% low is the number that matters, so it has to be available.
    let _guard = session();
    for _ in 0..20 {
        profile::begin_frame();
        std::thread::sleep(std::time::Duration::from_micros(500));
        let _ = profile::end_frame();
    }
    let times = profile::frame_times();
    assert_eq!(times.count(), 20);
    assert!(times.mean_nanos() >= 400_000, "{times:?}");
    assert!(times.percentile(0.99) >= times.mean_nanos(), "p99 is at least the mean");
    assert_eq!(profile::frame_count(), 20);
    profile::set_enabled(false);
}

#[test]
fn work_on_other_threads_lands_in_the_report() {
    // Hot-path writes are thread-local and merged at end_frame. A job system
    // that reported nothing would make the parallel half of the engine
    // invisible — the half most likely to be slow.
    let _guard = session();
    profile::begin_frame();
    let handles: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(|| {
                {
                    let _scope = profile::scope("job");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                // Each worker ends a frame to drain its thread-local data,
                // which is how the merge is reached. The scope must have
                // *closed* first: the guard records on drop, and the first
                // version of this test kept it alive past the drain, so four
                // workers' worth of data died with their threads.
                profile::end_frame();
            })
        })
        .collect();
    for handle in handles {
        handle.join().expect("worker");
    }
    let report = profile::end_frame();
    let stat = report.scope("job").expect("worker scopes should have merged");
    assert_eq!(stat.histogram.count(), 4, "one per worker");
    profile::set_enabled(false);
}

#[test]
fn trace_events_are_dropped_rather_than_growing_without_bound() {
    // A profiler that allocates mid-frame causes the stall it is measuring.
    let _guard = session();
    profile::set_event_capacity(16);
    profile::begin_frame();
    for _ in 0..200 {
        let _scope = profile::scope("spam");
    }
    let report = profile::end_frame();
    assert!(report.dropped_events > 0, "the ring should have filled");
    // And the statistics are unharmed, because they are aggregated rather than
    // stored.
    assert_eq!(report.scope("spam").expect("present").histogram.count(), 200);
    profile::set_event_capacity(16_384);
    profile::set_enabled(false);
}

#[test]
fn a_chrome_trace_is_written_and_looks_like_one() {
    let _guard = session();
    profile::set_event_capacity(1024);
    profile::begin_frame();
    {
        let _outer = profile::scope("outer");
        let _inner = profile::scope("inner");
    }
    let _ = profile::end_frame();

    let dir = std::env::temp_dir().join("mua-profile-trace");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("trace.json");
    let written = profile::write_chrome_trace(&path).expect("write");
    assert!(written >= 2, "both scopes should be in the trace");

    let text = std::fs::read_to_string(&path).expect("read back");
    assert!(text.contains("\"name\":\"outer\""), "{text}");
    assert!(text.contains("\"name\":\"inner\""));
    assert!(text.contains("\"ph\":\"X\""));
    assert!(text.contains("\"displayTimeUnit\":\"ms\""));
    // Balanced braces is a cheap stand-in for a JSON parser, and catches the
    // truncation that actually happens.
    assert_eq!(text.matches('{').count(), text.matches('}').count());
    assert_eq!(text.matches('[').count(), text.matches(']').count());

    std::fs::remove_dir_all(&dir).ok();
    profile::set_enabled(false);
}

#[test]
fn capturing_a_trace_drains_it() {
    // Holding them would grow without bound, and a profiler that leaks is a
    // profiler that gets turned off.
    let _guard = session();
    profile::begin_frame();
    {
        let _s = profile::scope("once");
    }
    let _ = profile::end_frame();

    let first = profile::ChromeTrace::capture();
    assert!(first.event_count() >= 1);
    let second = profile::ChromeTrace::capture();
    assert_eq!(second.event_count(), 0, "the second capture has nothing left");
    profile::set_enabled(false);
}

#[test]
fn a_summary_reads_as_a_profile() {
    let _guard = session();
    profile::begin_frame();
    {
        let _s = profile::scope("render");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    profile::counter("render.draw_calls").add(7);
    let report = profile::end_frame();

    let summary = report.summary(8);
    assert!(summary.contains("render"), "{summary}");
    assert!(summary.contains("draw_calls"), "{summary}");
    assert!(summary.contains("ms"), "{summary}");
    profile::set_enabled(false);
}

#[test]
fn resetting_clears_everything() {
    let _guard = session();
    let c = profile::counter("reset.me");
    profile::begin_frame();
    c.add(9);
    let _ = profile::end_frame();

    profile::reset();
    assert_eq!(c.get(), 0, "counters are zeroed, and the handle still works");
    assert_eq!(profile::frame_count(), 0);
    assert_eq!(profile::frame_times().count(), 0);
    profile::set_enabled(false);
}

#[test]
fn ending_a_frame_that_never_began_does_not_panic() {
    // A caller that instruments only part of its loop should get a useless
    // report, not a crash.
    let _guard = session();
    let report = profile::end_frame();
    assert_eq!(report.duration_nanos, 0);
    profile::set_enabled(false);
}
