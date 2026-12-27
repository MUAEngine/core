// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Coherent noise.
//!
//! Value noise with cubic interpolation, plus fractal Brownian motion layered
//! on top. Every function here is a pure function of `(seed, coordinate)` — it
//! stores no gradient table, so a value can be sampled at any coordinate, in
//! any order, on any thread, and will always agree.
//!
//! That property is what makes chunked world generation work: chunk boundaries
//! match because neighbouring chunks sample the same function, not because they
//! coordinate.

/// Hashes a lattice coordinate to a float in `[-1, 1]`.
///
/// The `u64`/`i64` casts here are deliberate bit reinterpretation, not numeric
/// conversion: we want the full bit pattern mixed, and wrapping is the point.
///
/// This is the whole basis of the crate's determinism: noise at a point depends
/// only on the integer lattice around it and the seed, never on traversal order.
#[inline]
#[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
fn hash_1d(seed: u64, x: i64) -> f32 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed;
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^= h >> 33;
    // Top 24 bits into [-1, 1].
    ((h >> 40) as f32 / 8_388_608.0) - 1.0
}

#[inline]
#[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
fn hash_2d(seed: u64, x: i64, y: i64) -> f32 {
    let k = (x as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(31));
    hash_1d(seed, k as i64)
}

#[inline]
#[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
fn hash_3d(seed: u64, x: i64, y: i64, z: i64) -> f32 {
    let k = (x as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(31))
        .wrapping_add((z as u64).wrapping_mul(0x1656_67B1_9E37_79F9).rotate_left(17));
    hash_1d(seed, k as i64)
}

/// Smoothstep, the interpolant for value noise.
///
/// `3t^2 - 2t^3` has zero first derivative at both ends, so adjacent lattice
/// cells join without a visible crease. A linear interpolant produces obvious
/// diamond artefacts; quintic would also zero the second derivative but costs
/// more than it is worth at this scale.
#[inline]
fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// 1D value noise in `[-1, 1]`.
#[must_use]
pub fn value_1d(seed: u64, x: f32) -> f32 {
    let xi = x.floor();
    let tx = smoothstep(x - xi);
    let x0 = xi as i64;
    lerp(hash_1d(seed, x0), hash_1d(seed, x0 + 1), tx)
}

/// 2D value noise in `[-1, 1]`.
#[must_use]
pub fn value_2d(seed: u64, x: f32, y: f32) -> f32 {
    let (xi, yi) = (x.floor(), y.floor());
    let (tx, ty) = (smoothstep(x - xi), smoothstep(y - yi));
    let (x0, y0) = (xi as i64, yi as i64);

    let v00 = hash_2d(seed, x0, y0);
    let v10 = hash_2d(seed, x0 + 1, y0);
    let v01 = hash_2d(seed, x0, y0 + 1);
    let v11 = hash_2d(seed, x0 + 1, y0 + 1);

    lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), ty)
}

/// 3D value noise in `[-1, 1]`.
#[must_use]
pub fn value_3d(seed: u64, x: f32, y: f32, z: f32) -> f32 {
    let (xi, yi, zi) = (x.floor(), y.floor(), z.floor());
    let (tx, ty, tz) = (smoothstep(x - xi), smoothstep(y - yi), smoothstep(z - zi));
    let (x0, y0, z0) = (xi as i64, yi as i64, zi as i64);

    let c = |dx: i64, dy: i64, dz: i64| hash_3d(seed, x0 + dx, y0 + dy, z0 + dz);

    let front = lerp(lerp(c(0, 0, 0), c(1, 0, 0), tx), lerp(c(0, 1, 0), c(1, 1, 0), tx), ty);
    let back = lerp(lerp(c(0, 0, 1), c(1, 0, 1), tx), lerp(c(0, 1, 1), c(1, 1, 1), tx), ty);
    lerp(front, back, tz)
}

/// Fractal Brownian motion: several octaves of value noise summed.
///
/// Each octave doubles the frequency and scales the amplitude by `persistence`,
/// which is what turns smooth noise into something that reads as terrain —
/// large features from the low octaves, detail from the high ones.
///
/// # Example
///
/// ```
/// use mua_procgen::noise::Fbm;
///
/// let fbm = Fbm::new(1234).octaves(5).persistence(0.5).frequency(0.02);
/// let h = fbm.sample_2d(10.0, 20.0);
/// assert!((-1.0..=1.0).contains(&h));
///
/// // Pure function of seed and coordinate.
/// assert_eq!(h, Fbm::new(1234).octaves(5).persistence(0.5).frequency(0.02).sample_2d(10.0, 20.0));
/// ```
#[derive(Clone, Debug)]
pub struct Fbm {
    seed: u64,
    octaves: u32,
    frequency: f32,
    persistence: f32,
    lacunarity: f32,
}

impl Fbm {
    /// Default fractal noise: 4 octaves, frequency 1, persistence 0.5.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { seed, octaves: 4, frequency: 1.0, persistence: 0.5, lacunarity: 2.0 }
    }

    /// Sets the octave count. Clamped to at least 1.
    #[must_use]
    pub const fn octaves(mut self, n: u32) -> Self {
        self.octaves = if n == 0 { 1 } else { n };
        self
    }

    /// Sets the base frequency — how large the biggest features are.
    #[must_use]
    pub const fn frequency(mut self, f: f32) -> Self {
        self.frequency = f;
        self
    }

    /// Sets amplitude falloff per octave. Below 1 for terrain-like output.
    #[must_use]
    pub const fn persistence(mut self, p: f32) -> Self {
        self.persistence = p;
        self
    }

    /// Sets frequency growth per octave. 2.0 is conventional.
    #[must_use]
    pub const fn lacunarity(mut self, l: f32) -> Self {
        self.lacunarity = l;
        self
    }

    /// The seed.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Samples in 1D. Normalized to `[-1, 1]`.
    #[must_use]
    pub fn sample_1d(&self, x: f32) -> f32 {
        let mut sum = 0.0;
        let mut amp = 1.0;
        let mut freq = self.frequency;
        let mut total_amp = 0.0;
        for octave in 0..self.octaves {
            sum += value_1d(self.seed.wrapping_add(u64::from(octave)), x * freq) * amp;
            total_amp += amp;
            amp *= self.persistence;
            freq *= self.lacunarity;
        }
        if total_amp <= f32::EPSILON {
            0.0
        } else {
            sum / total_amp
        }
    }

    /// Samples in 2D. Normalized to `[-1, 1]`.
    #[must_use]
    pub fn sample_2d(&self, x: f32, y: f32) -> f32 {
        let mut sum = 0.0;
        let mut amp = 1.0;
        let mut freq = self.frequency;
        let mut total_amp = 0.0;
        for octave in 0..self.octaves {
            // A different seed per octave, so octaves are not phase-locked.
            let s = self.seed.wrapping_add(u64::from(octave).wrapping_mul(0x9E37_79B9));
            sum += value_2d(s, x * freq, y * freq) * amp;
            total_amp += amp;
            amp *= self.persistence;
            freq *= self.lacunarity;
        }
        if total_amp <= f32::EPSILON {
            0.0
        } else {
            sum / total_amp
        }
    }

    /// Samples in 3D. Normalized to `[-1, 1]`.
    #[must_use]
    pub fn sample_3d(&self, x: f32, y: f32, z: f32) -> f32 {
        let mut sum = 0.0;
        let mut amp = 1.0;
        let mut freq = self.frequency;
        let mut total_amp = 0.0;
        for octave in 0..self.octaves {
            let s = self.seed.wrapping_add(u64::from(octave).wrapping_mul(0x9E37_79B9));
            sum += value_3d(s, x * freq, y * freq, z * freq) * amp;
            total_amp += amp;
            amp *= self.persistence;
            freq *= self.lacunarity;
        }
        if total_amp <= f32::EPSILON {
            0.0
        } else {
            sum / total_amp
        }
    }

    /// Samples in 2D, remapped to `[0, 1]`. Convenient for heightmaps.
    #[must_use]
    pub fn sample_2d_unit(&self, x: f32, y: f32) -> f32 {
        self.sample_2d(x, y).mul_add(0.5, 0.5).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Exact float comparison is deliberate throughout these tests: determinism
    // means bit-identical, and an epsilon comparison would not test it.
    #[test]
    #[allow(clippy::float_cmp)]
    fn noise_is_a_pure_function_of_seed_and_coordinate() {
        for i in 0..200 {
            let x = i as f32 * 0.37;
            assert_eq!(value_1d(1, x), value_1d(1, x));
            assert_eq!(value_2d(1, x, -x), value_2d(1, x, -x));
            assert_eq!(value_3d(1, x, -x, x * 2.0), value_3d(1, x, -x, x * 2.0));
        }
    }

    #[test]
    fn noise_stays_in_range() {
        for i in 0..5000 {
            let x = i as f32 * 0.131;
            let y = i as f32 * -0.217;
            assert!((-1.0..=1.0).contains(&value_1d(9, x)), "1d out of range at {x}");
            assert!((-1.0..=1.0).contains(&value_2d(9, x, y)), "2d out of range at {x},{y}");
            assert!((-1.0..=1.0).contains(&value_3d(9, x, y, x)), "3d out of range");
        }
    }

    #[test]
    fn noise_is_continuous_across_lattice_boundaries() {
        // The point of smoothstep: no crease where cells meet.
        let seed = 77;
        for cell in -5..5 {
            let boundary = cell as f32;
            let before = value_2d(seed, boundary - 1e-4, 0.5);
            let after = value_2d(seed, boundary + 1e-4, 0.5);
            assert!(
                (before - after).abs() < 1e-2,
                "discontinuity at x={boundary}: {before} -> {after}"
            );
        }
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn noise_at_integer_lattice_points_equals_the_hash() {
        // At an exact lattice point, interpolation weight is zero.
        for x in -10..10_i64 {
            let v = value_1d(5, x as f32);
            assert!((v - hash_1d(5, x)).abs() < 1e-6, "lattice value mismatch at {x}");
        }
    }

    #[test]
    fn different_seeds_give_different_fields() {
        let differing = (0..200)
            .filter(|i| {
                let x = *i as f32 * 0.3;
                (value_2d(1, x, x) - value_2d(2, x, x)).abs() > 1e-4
            })
            .count();
        assert!(differing > 190, "seeds look correlated: {differing}/200 differed");
    }

    #[test]
    fn noise_actually_varies() {
        let samples: Vec<f32> = (0..500).map(|i| value_2d(3, i as f32 * 0.21, 0.0)).collect();
        let min = samples.iter().copied().fold(f32::MAX, f32::min);
        let max = samples.iter().copied().fold(f32::MIN, f32::max);
        assert!(max - min > 0.5, "noise is too flat: range {min}..{max}");
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn fbm_is_deterministic_and_in_range() {
        let fbm = Fbm::new(0xBEEF).octaves(6).frequency(0.05);
        for i in 0..500 {
            let (x, y) = (i as f32 * 1.3, i as f32 * -0.7);
            let a = fbm.sample_2d(x, y);
            let b = Fbm::new(0xBEEF).octaves(6).frequency(0.05).sample_2d(x, y);
            assert_eq!(a, b, "fbm not reproducible at {x},{y}");
            assert!((-1.0..=1.0).contains(&a), "fbm out of range: {a}");
        }
    }

    #[test]
    fn fbm_unit_range_is_zero_to_one() {
        let fbm = Fbm::new(12).octaves(5);
        for i in 0..1000 {
            let v = fbm.sample_2d_unit(i as f32 * 0.37, i as f32 * 0.11);
            assert!((0.0..=1.0).contains(&v), "unit fbm out of range: {v}");
        }
    }

    #[test]
    fn more_octaves_add_detail_not_magnitude() {
        // Normalization means amplitude stays bounded as octaves increase.
        for n in 1..=8 {
            let fbm = Fbm::new(1).octaves(n).frequency(0.1);
            let max =
                (0..500).map(|i| fbm.sample_2d(i as f32 * 0.9, 0.0).abs()).fold(0.0_f32, f32::max);
            assert!(max <= 1.0 + 1e-5, "{n} octaves overflowed range: {max}");
        }
    }

    #[test]
    fn zero_octaves_is_clamped_rather_than_dividing_by_zero() {
        let v = Fbm::new(1).octaves(0).sample_2d(1.0, 1.0);
        assert!(v.is_finite(), "got {v}");
    }

    #[test]
    fn chunked_sampling_matches_whole_field_sampling() {
        // The property that makes chunked world generation possible: sampling a
        // region in pieces must equal sampling it all at once.
        let fbm = Fbm::new(0x00C0_FFEE).octaves(4).frequency(0.1);

        let whole: Vec<f32> = (0..64)
            .flat_map(|y| (0..64).map(move |x| (x, y)))
            .map(|(x, y)| fbm.sample_2d(x as f32, y as f32))
            .collect();

        let mut chunked = vec![0.0_f32; 64 * 64];
        for cy in 0..4 {
            for cx in 0..4 {
                for y in 0..16 {
                    for x in 0..16 {
                        let (gx, gy) = (cx * 16 + x, cy * 16 + y);
                        chunked[gy * 64 + gx] = fbm.sample_2d(gx as f32, gy as f32);
                    }
                }
            }
        }
        assert_eq!(whole, chunked, "chunk boundaries do not agree with the whole field");
    }

    #[test]
    fn parallel_sampling_matches_sequential() {
        let fbm = Fbm::new(31).octaves(5).frequency(0.08);
        let sequential: Vec<f32> = (0..2000).map(|i| fbm.sample_2d(i as f32 * 0.3, 7.0)).collect();

        let parallel: Vec<f32> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|t| {
                    let fbm = &fbm;
                    s.spawn(move || {
                        (t * 500..(t + 1) * 500)
                            .map(|i| fbm.sample_2d(i as f32 * 0.3, 7.0))
                            .collect::<Vec<f32>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });

        assert_eq!(sequential, parallel, "generation is order-dependent");
    }
}
