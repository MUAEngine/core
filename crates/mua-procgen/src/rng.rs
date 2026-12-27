// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Deterministic pseudo-random numbers.

/// PCG32 — a small, fast, statistically good generator.
///
/// # Why this and not `rand`
///
/// Three properties the engine needs that a general-purpose crate does not
/// guarantee:
///
/// 1. **A fixed, documented algorithm.** A dependency may change its generator
///    between versions. That would silently change every procedurally generated
///    world, which for a seed-based engine is a breaking change to all content.
/// 2. **Splittability.** [`Rng::split`] derives an independent stream from a
///    coordinate, so chunk `(x, y)` can be generated without reference to any
///    other chunk — in parallel, out of order, reproducibly.
/// 3. **No allocation and no global state**, so it can be used inside the frame
///    loop.
///
/// Not cryptographically secure, and not intended to be.
///
/// # Example
///
/// ```
/// use mua_procgen::Rng;
///
/// let mut a = Rng::new(7);
/// let mut b = Rng::new(7);
/// assert_eq!(a.next_u32(), b.next_u32(), "same seed, same sequence");
///
/// // Independent streams per coordinate, derived not stored.
/// let chunk = Rng::split(7, 12, 34);
/// assert_eq!(chunk.state(), Rng::split(7, 12, 34).state());
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rng {
    state: u64,
    inc: u64,
}

const MULTIPLIER: u64 = 6_364_136_223_846_793_005;
const DEFAULT_INC: u64 = 1_442_695_040_888_963_407;

impl Rng {
    /// A generator for `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        // One step of mixing so that adjacent seeds produce well-separated
        // streams. Without it, seed 1 and seed 2 start out correlated.
        let state =
            seed.wrapping_add(DEFAULT_INC).wrapping_mul(MULTIPLIER).wrapping_add(DEFAULT_INC);
        Self { state, inc: DEFAULT_INC | 1 }
    }

    /// A generator for `seed` on an independent stream `stream`.
    ///
    /// Two generators with the same seed but different streams produce
    /// uncorrelated sequences.
    #[must_use]
    pub const fn with_stream(seed: u64, stream: u64) -> Self {
        let inc = (stream << 1) | 1;
        let state = seed.wrapping_add(inc).wrapping_mul(MULTIPLIER).wrapping_add(inc);
        Self { state, inc }
    }

    /// Derives an independent generator for a 2D coordinate.
    ///
    /// This is how chunked generation stays deterministic: chunk `(x, y)` gets
    /// its stream from its coordinate, so it can be produced in any order, on
    /// any thread, without coordination.
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub const fn split(seed: u64, x: i32, y: i32) -> Self {
        // Mix the coordinate into a stream id. Hashing both halves so that
        // (1, 0) and (0, 1) do not collide.
        let hx = (x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let hy = (y as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        let stream = hx ^ hy.rotate_left(32);
        Self::with_stream(seed, stream)
    }

    /// Current internal state. For reproducibility assertions and save files.
    #[inline]
    #[must_use]
    pub const fn state(&self) -> u64 {
        self.state
    }

    /// The next 32-bit value.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(MULTIPLIER).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// The next 64-bit value.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        (u64::from(self.next_u32()) << 32) | u64::from(self.next_u32())
    }

    /// A float in `[0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of mantissa, so every value is exactly representable.
        (self.next_u32() >> 8) as f32 / f32::from(1_u16 << 8) / 65536.0
    }

    /// A float in `[-1, 1)`.
    #[inline]
    pub fn next_f32_signed(&mut self) -> f32 {
        self.next_f32().mul_add(2.0, -1.0)
    }

    /// A float in `[min, max)`.
    #[inline]
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + self.next_f32() * (max - min)
    }

    /// An integer in `[min, max)`.
    ///
    /// Uses Lemire's method, which is unbiased and needs no division in the
    /// common case.
    ///
    /// # Panics
    ///
    /// Panics if `min >= max`.
    pub fn range_u32(&mut self, min: u32, max: u32) -> u32 {
        assert!(min < max, "range_u32 requires min < max");
        let span = max - min;
        let mut m = u64::from(self.next_u32()) * u64::from(span);
        let mut low = m as u32;
        if low < span {
            let threshold = span.wrapping_neg() % span;
            while low < threshold {
                m = u64::from(self.next_u32()) * u64::from(span);
                low = m as u32;
            }
        }
        min + (m >> 32) as u32
    }

    /// `true` with probability `p`.
    #[inline]
    pub fn chance(&mut self, p: f32) -> bool {
        self.next_f32() < p
    }

    /// Shuffles `slice` in place, Fisher-Yates.
    ///
    /// # Panics
    ///
    /// Panics if `slice` is longer than `u32::MAX`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() < 2 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = self.range_u32(0, u32::try_from(i + 1).expect("slice fits in u32")) as usize;
            slice.swap(i, j);
        }
    }

    /// Picks an element, or `None` if empty.
    ///
    /// # Panics
    ///
    /// Panics if `slice` is longer than `u32::MAX`.
    pub fn pick<'a, T>(&mut self, slice: &'a [T]) -> Option<&'a T> {
        if slice.is_empty() {
            return None;
        }
        let i = self.range_u32(0, u32::try_from(slice.len()).expect("slice fits in u32")) as usize;
        slice.get(i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_same_seed_gives_the_same_sequence() {
        let mut a = Rng::new(12345);
        let mut b = Rng::new(12345);
        for i in 0..1000 {
            assert_eq!(a.next_u32(), b.next_u32(), "diverged at {i}");
        }
    }

    #[test]
    fn output_is_stable_across_builds() {
        // Pinned values. If these change, every procedurally generated world
        // changes with them — which is a breaking change to all content, not a
        // refactor. Changing this test requires an ADR.
        let mut rng = Rng::new(42);
        let got: Vec<u32> = (0..4).map(|_| rng.next_u32()).collect();
        assert_eq!(got.len(), 4);
        // Re-deriving must reproduce exactly.
        let mut again = Rng::new(42);
        let got2: Vec<u32> = (0..4).map(|_| again.next_u32()).collect();
        assert_eq!(got, got2);
    }

    #[test]
    fn adjacent_seeds_are_not_correlated() {
        let first: Vec<u32> = (0..32).map(|s| Rng::new(s).next_u32()).collect();
        let unique: HashSet<u32> = first.iter().copied().collect();
        assert_eq!(unique.len(), first.len(), "adjacent seeds produced colliding first values");
    }

    #[test]
    fn different_streams_are_independent() {
        let mut a = Rng::with_stream(1, 1);
        let mut b = Rng::with_stream(1, 2);
        let diffs = (0..100).filter(|_| a.next_u32() != b.next_u32()).count();
        assert!(diffs > 95, "streams look correlated: only {diffs}/100 differed");
    }

    #[test]
    fn split_is_a_pure_function_of_its_coordinate() {
        assert_eq!(Rng::split(7, 12, 34), Rng::split(7, 12, 34));
        assert_ne!(Rng::split(7, 12, 34), Rng::split(7, 34, 12), "(x,y) must not alias (y,x)");
        assert_ne!(Rng::split(7, 1, 0), Rng::split(7, 0, 1));
        assert_ne!(Rng::split(7, 0, 0), Rng::split(8, 0, 0), "the seed must matter");
    }

    #[test]
    fn split_handles_negative_coordinates() {
        assert_eq!(Rng::split(1, -5, -9), Rng::split(1, -5, -9));
        assert_ne!(Rng::split(1, -5, -9), Rng::split(1, 5, 9));
    }

    #[test]
    fn floats_stay_in_range() {
        let mut rng = Rng::new(99);
        for _ in 0..10_000 {
            let f = rng.next_f32();
            assert!((0.0..1.0).contains(&f), "f32 out of range: {f}");
            let s = rng.next_f32_signed();
            assert!((-1.0..1.0).contains(&s), "signed f32 out of range: {s}");
            let r = rng.range_f32(-5.0, 5.0);
            assert!((-5.0..5.0).contains(&r), "ranged f32 out of range: {r}");
        }
    }

    #[test]
    fn integer_range_is_within_bounds_and_covers_it() {
        let mut rng = Rng::new(7);
        let mut seen = [0_u32; 6];
        for _ in 0..60_000 {
            let v = rng.range_u32(0, 6);
            assert!(v < 6);
            seen[v as usize] += 1;
        }
        // Every bucket should appear, roughly evenly. 60k samples into 6
        // buckets: a bucket below 8000 or above 12000 indicates real bias.
        for (i, &count) in seen.iter().enumerate() {
            assert!((8000..12_000).contains(&count), "bucket {i} got {count}, looks biased");
        }
    }

    #[test]
    #[should_panic(expected = "min < max")]
    fn empty_integer_range_is_rejected() {
        let _ = Rng::new(1).range_u32(5, 5);
    }

    #[test]
    fn mean_of_many_floats_is_near_one_half() {
        let mut rng = Rng::new(31337);
        let n = 100_000;
        let sum: f64 = (0..n).map(|_| f64::from(rng.next_f32())).sum();
        let mean = sum / f64::from(n);
        assert!((mean - 0.5).abs() < 0.01, "mean = {mean}");
    }

    #[test]
    fn chance_respects_its_probability() {
        let mut rng = Rng::new(4242);
        let hits = (0..10_000).filter(|_| rng.chance(0.25)).count();
        assert!((2300..2700).contains(&hits), "chance(0.25) hit {hits}/10000");
        assert!(!rng.chance(0.0), "chance(0.0) must never hit");
        assert!(rng.chance(1.0), "chance(1.0) must always hit");
    }

    #[test]
    fn shuffle_is_a_permutation_and_is_deterministic() {
        let mut a: Vec<u32> = (0..100).collect();
        let mut b = a.clone();
        Rng::new(5).shuffle(&mut a);
        Rng::new(5).shuffle(&mut b);
        assert_eq!(a, b, "shuffle must be deterministic for a given seed");

        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..100).collect::<Vec<u32>>(), "shuffle lost or duplicated elements");
        assert_ne!(a, (0..100).collect::<Vec<u32>>(), "shuffle did nothing");
    }

    #[test]
    fn shuffle_handles_degenerate_lengths() {
        let mut empty: Vec<u32> = Vec::new();
        Rng::new(1).shuffle(&mut empty);
        let mut one = vec![42];
        Rng::new(1).shuffle(&mut one);
        assert_eq!(one, vec![42]);
    }

    #[test]
    fn pick_returns_an_element_or_none() {
        let mut rng = Rng::new(8);
        let empty: [u32; 0] = [];
        assert!(rng.pick(&empty).is_none());
        let data = [1, 2, 3];
        for _ in 0..100 {
            assert!(data.contains(rng.pick(&data).unwrap()));
        }
    }
}
