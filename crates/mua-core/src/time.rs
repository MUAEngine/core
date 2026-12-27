// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Fixed-timestep accumulation.

use std::time::Duration;

/// What [`Time::step`] asks the caller to do next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeStep {
    /// Run one fixed simulation tick.
    Simulate,
    /// No tick is due; render with the given interpolation factor.
    Render {
        /// Position between the previous and next tick, in `[0, 1)`. Render
        /// interpolates by this to avoid temporal aliasing.
        alpha_millis: u32,
    },
}

/// Accumulates real time and hands out fixed simulation ticks.
///
/// # Why fixed
///
/// A variable timestep makes simulation non-deterministic: the same inputs
/// produce different results depending on frame rate, which breaks replay
/// (NFR-06) and makes physics unstable. Simulation runs at a fixed rate;
/// rendering runs as fast as it can and interpolates.
///
/// # Spiral of death
///
/// If simulation cannot keep up, the accumulator grows, which makes it fall
/// further behind. [`Time::step`] caps the number of ticks per frame, so the
/// engine runs in slow motion rather than freezing.
#[derive(Debug)]
pub struct Time {
    tick: Duration,
    accumulated: Duration,
    max_ticks_per_frame: u32,
    ticks_this_frame: u32,
    total_ticks: u64,
    elapsed: Duration,
    dropped_frames: u64,
}

impl Time {
    /// Simulation at `hz` ticks per second.
    ///
    /// # Panics
    ///
    /// Panics if `hz` is zero.
    #[must_use]
    pub fn new(hz: u32) -> Self {
        assert!(hz > 0, "simulation rate must be positive");
        Self {
            tick: Duration::from_nanos(1_000_000_000 / u64::from(hz)),
            accumulated: Duration::ZERO,
            max_ticks_per_frame: 8,
            ticks_this_frame: 0,
            total_ticks: 0,
            elapsed: Duration::ZERO,
            dropped_frames: 0,
        }
    }

    /// The fixed tick duration.
    #[inline]
    #[must_use]
    pub const fn tick(&self) -> Duration {
        self.tick
    }

    /// Tick duration in seconds, for integration.
    #[inline]
    #[must_use]
    pub fn delta_seconds(&self) -> f32 {
        self.tick.as_secs_f32()
    }

    /// Total ticks simulated since construction.
    #[inline]
    #[must_use]
    pub const fn total_ticks(&self) -> u64 {
        self.total_ticks
    }

    /// Total simulated time.
    #[inline]
    #[must_use]
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// Frames where the tick cap was hit and time was discarded. A non-zero
    /// value means simulation is not keeping up.
    #[inline]
    #[must_use]
    pub const fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }

    /// Feeds real elapsed time in. Call once per frame, before stepping.
    pub fn advance(&mut self, real_delta: Duration) {
        self.accumulated += real_delta;
        self.ticks_this_frame = 0;

        let cap = self.tick * self.max_ticks_per_frame;
        if self.accumulated > cap {
            // Run in slow motion rather than spiralling.
            self.accumulated = cap;
            self.dropped_frames += 1;
        }
    }

    /// Drives the frame loop. Call repeatedly until it returns
    /// [`TimeStep::Render`].
    pub fn step(&mut self) -> TimeStep {
        if self.accumulated >= self.tick && self.ticks_this_frame < self.max_ticks_per_frame {
            self.accumulated -= self.tick;
            self.ticks_this_frame += 1;
            self.total_ticks += 1;
            self.elapsed += self.tick;
            return TimeStep::Simulate;
        }
        let alpha = self.accumulated.as_secs_f64() / self.tick.as_secs_f64();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let alpha_millis = (alpha.clamp(0.0, 1.0) * 1000.0) as u32;
        TimeStep::Render { alpha_millis }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_tick_worth_of_time_yields_exactly_one_tick() {
        let mut t = Time::new(60);
        t.advance(t.tick());
        assert_eq!(t.step(), TimeStep::Simulate);
        assert!(matches!(t.step(), TimeStep::Render { .. }));
        assert_eq!(t.total_ticks(), 1);
    }

    #[test]
    fn partial_time_yields_no_tick_but_accumulates() {
        let mut t = Time::new(60);
        t.advance(t.tick() / 2);
        assert!(matches!(t.step(), TimeStep::Render { .. }));
        assert_eq!(t.total_ticks(), 0);

        t.advance(t.tick() / 2);
        assert_eq!(t.step(), TimeStep::Simulate, "the two halves should make one tick");
    }

    #[test]
    fn three_ticks_of_time_yields_three_ticks() {
        let mut t = Time::new(60);
        t.advance(t.tick() * 3);
        let mut ticks = 0;
        while t.step() == TimeStep::Simulate {
            ticks += 1;
        }
        assert_eq!(ticks, 3);
    }

    #[test]
    fn a_long_stall_is_capped_rather_than_spiralling() {
        let mut t = Time::new(60);
        t.advance(Duration::from_secs(10)); // 600 ticks' worth
        let mut ticks = 0;
        while t.step() == TimeStep::Simulate {
            ticks += 1;
            assert!(ticks <= 64, "the tick cap is not holding");
        }
        assert_eq!(ticks, 8, "capped to max_ticks_per_frame");
        assert_eq!(t.dropped_frames(), 1, "the drop should be reported, not hidden");
    }

    #[test]
    fn elapsed_time_is_exactly_ticks_times_tick_duration() {
        let mut t = Time::new(50);
        for _ in 0..10 {
            t.advance(t.tick());
            while t.step() == TimeStep::Simulate {}
        }
        assert_eq!(t.total_ticks(), 10);
        assert_eq!(t.elapsed(), t.tick() * 10, "simulated time must be exact, not drifting");
    }

    #[test]
    fn render_alpha_reflects_the_partial_tick() {
        let mut t = Time::new(60);
        t.advance(t.tick() / 2);
        match t.step() {
            TimeStep::Render { alpha_millis } => {
                assert!((490..=510).contains(&alpha_millis), "alpha = {alpha_millis}");
            }
            TimeStep::Simulate => panic!("should not tick on half a tick"),
        }
    }

    #[test]
    fn delta_seconds_matches_the_rate() {
        assert!((Time::new(60).delta_seconds() - 1.0 / 60.0).abs() < 1e-4);
        assert!((Time::new(120).delta_seconds() - 1.0 / 120.0).abs() < 1e-4);
    }

    #[test]
    #[should_panic(expected = "must be positive")]
    fn zero_rate_is_rejected() {
        let _ = Time::new(0);
    }
}
