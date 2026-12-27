// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad
//
// Micro-benchmark isolating the operations the spin sample spends its time in.
// Run with `cargo run --release --bench ops`.
//
// Deliberately a plain binary rather than a criterion harness: this needs to
// answer "which of these four calls is the expensive one", and a dependency
// would be more machinery than the question deserves.

//! Micro-benchmarks for the hot math operations.

use std::hint::black_box;
use std::time::Instant;

use mua_math::{Affine3, Mat4, Quat, Vec3};

const N: usize = 1_000_000;

fn bench<F: FnMut()>(name: &str, iters: usize, mut f: F) -> f64 {
    // Warm up, so the first measurement is not the page-fault pass.
    for _ in 0..(iters / 10).max(1) {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let ns = elapsed.as_nanos() as f64 / iters as f64;
    println!("  {name:<38} {ns:>8.2} ns");
    ns
}

fn main() {
    println!("mua-math micro-benchmarks ({N} element passes where noted)\n");

    println!("per-call cost:");
    let axis = black_box(Vec3::new(0.3, 1.0, -0.5));
    let angle = black_box(0.017_f32);
    let q = Quat::from_axis_angle(axis, angle);
    let a = Affine3::from_scale_rotation_translation(Vec3::ONE, q, Vec3::new(1.0, 2.0, 3.0));

    let t_axis_angle = bench("Quat::from_axis_angle", 2_000_000, || {
        black_box(Quat::from_axis_angle(black_box(axis), black_box(angle)));
    });
    let _t_mat_from_quat = bench("Mat4::from_quat", 2_000_000, || {
        black_box(Mat4::from_quat(black_box(q)));
    });
    let t_aff_from_quat = bench("Affine3::from_quat", 2_000_000, || {
        black_box(Affine3::from_quat(black_box(q)));
    });
    let t_mul_affine = bench("Affine3::mul_affine", 2_000_000, || {
        black_box(black_box(&a).mul_affine(black_box(&a)));
    });
    let _t_mul_quat = bench("Quat::mul_quat", 2_000_000, || {
        black_box(black_box(q).mul_quat(black_box(q)));
    });

    println!("\n  spin's inner loop = from_axis_angle + from_quat + mul_affine");
    println!("  predicted           {:>8.2} ns", t_axis_angle + t_aff_from_quat + t_mul_affine);

    println!("\nbulk passes over {N} elements:");
    let mut transforms: Vec<Affine3> = (0..N)
        .map(|i| Affine3::from_translation(Vec3::new(i as f32, (i as f32 * 0.1).sin(), 0.0)))
        .collect();
    let spins: Vec<(Vec3, f32)> =
        (0..N).map(|i| (Vec3::new((i as f32).sin(), 1.0, 0.0).normalize(), 0.5)).collect();

    let dt = 1.0 / 60.0;

    let start = Instant::now();
    for (t, (ax, rate)) in transforms.iter_mut().zip(spins.iter()) {
        let delta = Quat::from_axis_angle(*ax, rate * dt);
        *t = Affine3::from_quat(delta).mul_affine(t);
    }
    let full = start.elapsed();
    println!(
        "  full inner loop                   {:>8.2} ms  ({:.2} ns/entity)",
        full.as_secs_f64() * 1000.0,
        full.as_nanos() as f64 / N as f64
    );

    // Memory-traffic floor: how long does merely touching every transform take?
    let start = Instant::now();
    for t in &mut transforms {
        t.translation.x += 1.0;
    }
    let touch = start.elapsed();
    println!(
        "  read+write every Affine3 only     {:>8.2} ms  ({:.2} ns/entity)",
        touch.as_secs_f64() * 1000.0,
        touch.as_nanos() as f64 / N as f64
    );
    println!("    -> this is the memory floor; no arithmetic can go below it");

    black_box(&transforms);
    println!(
        "\n  bytes moved per pass: {} MB (64 B read + 64 B write + 16 B spin)",
        (N * 144) / (1024 * 1024)
    );
    let gbps = (N as f64 * 144.0) / full.as_secs_f64() / 1e9;
    println!("  effective bandwidth during the full loop: {gbps:.1} GB/s");
}
