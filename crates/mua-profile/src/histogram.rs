// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! A fixed-memory histogram of durations.
//!
//! # Why not just a mean
//!
//! A mean frame time of 14 ms sounds fine and can contain a 60 ms stall every
//! second, which is the one a player actually feels. **The 1% low is the
//! number that matters**, and you cannot recover a percentile from a mean.
//!
//! Keeping every sample would give exact percentiles and unbounded memory. A
//! reservoir would give bounded memory and a different answer every run. This
//! is the third option: log-spaced buckets, so memory is fixed, the answer is
//! deterministic, and the error is a known fraction of the value rather than an
//! unknown fraction of the distribution.

/// Buckets per power of two.
///
/// Four gives at most ~19% relative error within a bucket, which is far below
/// the resolution at which a frame-time percentile is acted on. Doubling it
/// doubles the memory and buys precision nobody uses.
const BUCKETS_PER_OCTAVE: usize = 4;

/// Number of octaves covered, starting at 1 nanosecond.
///
/// 40 octaves reaches ~18 minutes, which is past any plausible frame.
const OCTAVES: usize = 40;

/// Total buckets.
const BUCKETS: usize = OCTAVES * BUCKETS_PER_OCTAVE;

/// A log-bucketed distribution of nanosecond durations.
///
/// About 1.3 KB, fixed, however many samples it sees.
#[derive(Clone)]
pub struct Histogram {
    buckets: [u32; BUCKETS],
    count: u64,
    total: u64,
    min: u64,
    max: u64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self::new()
    }
}

// Printing 160 bucket counts into a test failure helps nobody, so this prints
// the summary rather than the state. Deliberately not derived.
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for Histogram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Histogram")
            .field("count", &self.count)
            .field("mean_ns", &self.mean_nanos())
            .field("min_ns", &self.min())
            .field("max_ns", &self.max())
            .finish()
    }
}

impl Histogram {
    /// An empty histogram.
    #[must_use]
    pub const fn new() -> Self {
        Self { buckets: [0; BUCKETS], count: 0, total: 0, min: u64::MAX, max: 0 }
    }

    /// Which bucket a duration falls in.
    fn bucket_of(nanos: u64) -> usize {
        if nanos == 0 {
            return 0;
        }
        // The octave is the position of the highest set bit; the sub-bucket is
        // the next two bits, which is the mantissa at this resolution.
        let octave = 63 - nanos.leading_zeros() as usize;
        let shift = octave.saturating_sub(2);
        let mantissa = ((nanos >> shift) & 0b11) as usize;
        let index = octave * BUCKETS_PER_OCTAVE + mantissa;
        index.min(BUCKETS - 1)
    }

    /// Records one sample.
    ///
    /// Branch-free apart from the min and max, and touches one cache line of
    /// the bucket array — cheap enough to call on every scope exit, which is
    /// the point.
    pub fn record(&mut self, nanos: u64) {
        let index = Self::bucket_of(nanos);
        self.buckets[index] = self.buckets[index].saturating_add(1);
        self.count += 1;
        self.total = self.total.saturating_add(nanos);
        self.min = self.min.min(nanos);
        self.max = self.max.max(nanos);
    }

    /// How many samples.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// `true` when nothing has been recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Smallest sample, or 0 when empty.
    #[must_use]
    pub const fn min(&self) -> u64 {
        if self.count == 0 {
            0
        } else {
            self.min
        }
    }

    /// Largest sample.
    #[must_use]
    pub const fn max(&self) -> u64 {
        self.max
    }

    /// Sum of every sample.
    #[must_use]
    pub const fn total_nanos(&self) -> u64 {
        self.total
    }

    /// Arithmetic mean, exact — it is kept as a running total rather than
    /// derived from the buckets.
    #[must_use]
    pub fn mean_nanos(&self) -> u64 {
        self.total.checked_div(self.count).unwrap_or(0)
    }

    /// The value below which `fraction` of samples fall.
    ///
    /// `fraction` is clamped to `[0, 1]`. The result is the **upper edge** of
    /// the bucket the percentile lands in, so it never understates — a budget
    /// check should fail on the pessimistic reading, not pass on the
    /// optimistic one.
    #[must_use]
    pub fn percentile(&self, fraction: f64) -> u64 {
        if self.count == 0 {
            return 0;
        }
        let fraction = fraction.clamp(0.0, 1.0);
        // `ceil` so that p100 reaches the last sample rather than the one
        // before it.
        let target = (fraction * self.count as f64).ceil().max(1.0) as u64;
        let mut seen = 0_u64;
        for (index, bucket) in self.buckets.iter().enumerate() {
            seen += u64::from(*bucket);
            if seen >= target {
                let upper = Self::bucket_ceiling(index);
                return upper.min(self.max).max(self.min);
            }
        }
        self.max
    }

    /// The exclusive upper edge of a bucket.
    fn bucket_ceiling(index: usize) -> u64 {
        let octave = index / BUCKETS_PER_OCTAVE;
        let mantissa = (index % BUCKETS_PER_OCTAVE) as u64;
        // Below 4 nanoseconds a bucket holds exactly one value, and that value
        // is the mantissa — there are no bits left for a mantissa to mean
        // anything else.
        if octave < 2 {
            return mantissa + 1;
        }
        let shift = octave - 2;
        ((5 + mantissa) << shift) - 1
    }

    /// Folds another histogram into this one.
    ///
    /// For merging per-thread data at the end of a frame, which is the only
    /// place threads meet.
    pub fn merge(&mut self, other: &Self) {
        for (mine, theirs) in self.buckets.iter_mut().zip(other.buckets.iter()) {
            *mine = mine.saturating_add(*theirs);
        }
        self.count += other.count;
        self.total = self.total.saturating_add(other.total);
        if other.count > 0 {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
        }
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        *self = Self::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_histogram_reports_zeros_rather_than_garbage() {
        let h = Histogram::new();
        assert_eq!(h.count(), 0);
        assert_eq!(h.min(), 0, "not u64::MAX, which is what the sentinel holds");
        assert_eq!(h.max(), 0);
        assert_eq!(h.mean_nanos(), 0);
        assert_eq!(h.percentile(0.5), 0);
        assert!(h.is_empty());
    }

    #[test]
    fn the_mean_is_exact_not_bucketed() {
        // Kept as a running total precisely so that the common number is not
        // subject to bucket error.
        let mut h = Histogram::new();
        for v in [100, 200, 300, 400] {
            h.record(v);
        }
        assert_eq!(h.mean_nanos(), 250);
        assert_eq!(h.total_nanos(), 1000);
        assert_eq!(h.min(), 100);
        assert_eq!(h.max(), 400);
    }

    #[test]
    fn percentiles_land_within_the_bucket_error() {
        // 1..=1000 nanoseconds. The median is 500, and four buckets per octave
        // means at most about 19% relative error.
        let mut h = Histogram::new();
        for v in 1..=1000_u64 {
            h.record(v);
        }
        let median = h.percentile(0.5);
        assert!((400..=620).contains(&median), "median {median} is outside the bucket error");
        let p99 = h.percentile(0.99);
        assert!((950..=1000).contains(&p99), "p99 {p99}");
        assert_eq!(h.percentile(1.0), 1000, "p100 is the largest sample");
    }

    #[test]
    fn a_percentile_never_understates() {
        // A budget check should fail on the pessimistic reading rather than
        // pass on the optimistic one.
        let mut h = Histogram::new();
        for _ in 0..99 {
            h.record(1_000_000);
        }
        h.record(60_000_000); // one 60 ms stall in a hundred frames
        let p99 = h.percentile(0.99);
        assert!(p99 >= 1_000_000, "p99 {p99}");
        assert_eq!(h.percentile(1.0), 60_000_000, "the stall must be visible at p100");
        // And the mean hides it, which is the whole argument for this type.
        assert!(h.mean_nanos() < 2_000_000, "the mean looks fine: {}", h.mean_nanos());
    }

    #[test]
    fn the_distribution_survives_across_many_orders_of_magnitude() {
        let mut h = Histogram::new();
        for exponent in 0..30 {
            h.record(1 << exponent);
        }
        assert_eq!(h.count(), 30);
        assert_eq!(h.min(), 1);
        assert_eq!(h.max(), 1 << 29);
        assert!(h.percentile(1.0) >= 1 << 29);
    }

    #[test]
    fn zero_and_huge_values_do_not_escape_the_bucket_array() {
        let mut h = Histogram::new();
        h.record(0);
        h.record(u64::MAX);
        h.record(u64::MAX / 2);
        assert_eq!(h.count(), 3);
        assert_eq!(h.min(), 0);
        assert_eq!(h.max(), u64::MAX);
    }

    #[test]
    fn merging_adds_two_distributions() {
        // The only place threads meet: per-thread histograms folded together
        // at the end of a frame.
        let mut a = Histogram::new();
        let mut b = Histogram::new();
        for v in [10, 20, 30] {
            a.record(v);
        }
        for v in [40, 50] {
            b.record(v);
        }
        a.merge(&b);
        assert_eq!(a.count(), 5);
        assert_eq!(a.min(), 10);
        assert_eq!(a.max(), 50);
        assert_eq!(a.total_nanos(), 150);
    }

    #[test]
    fn merging_an_empty_histogram_changes_nothing() {
        let mut a = Histogram::new();
        a.record(42);
        let before = (a.count(), a.min(), a.max(), a.mean_nanos());
        a.merge(&Histogram::new());
        assert_eq!((a.count(), a.min(), a.max(), a.mean_nanos()), before);
    }

    #[test]
    fn memory_is_fixed_whatever_it_sees() {
        // The argument for buckets over keeping samples: a million frames cost
        // the same as one.
        let mut h = Histogram::new();
        for i in 0..1_000_000_u64 {
            h.record(i % 50_000);
        }
        assert_eq!(h.count(), 1_000_000);
        assert_eq!(std::mem::size_of::<Histogram>(), BUCKETS * 4 + 8 * 4);
    }

    #[test]
    fn clearing_returns_it_to_empty() {
        let mut h = Histogram::new();
        h.record(5);
        h.clear();
        assert!(h.is_empty());
        assert_eq!(h.max(), 0);
    }
}
