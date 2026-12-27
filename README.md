<!--
  SPDX-License-Identifier: MIT
  Copyright (c) 2026 Maifee Ul Asad
-->

# MUA Engine — core

> Author: **Maifee Ul Asad** · License: **MIT**

The engine runtime: entity storage, the job system, the frame graph, assets,
math and memory. Everything that is the engine and is not a device, a backend
or a tool.

**Layer L2.** Depends downward on `platform` (L1) and `native` (L0), and on
nothing above. See the [architecture overview](https://github.com/MUAEngine/docs/blob/main/analysis/04-architecture-overview.md).

---

## Crates

| Crate | Layer | Status | What |
|-------|-------|--------|------|
| `mua-math` | L2 | **working** | Vectors, quaternions, matrices, and `Affine3` — a 64-byte, one-cache-line transform |
| `mua-mem` | L2 | **working** | `Arena` bump allocator; `HandleTable` with generational handles |
| `mua-core` | L2 | **working** | Archetype ECS, `JobPool` parallel-for, fixed-timestep `Time` |
| `mua-procgen` | L2 | **working** | Deterministic PRNG, coherent noise, mesh generation |
| `mua-vfs` | L1 | **working** | Mountable sources in one path space, with paths that cannot escape a mount |
| `mua-asset` | L2 | **working** | Reference-counted handles, dependency tracking, hot reload |
| `mua-profile` | L2 | **working** | Scopes, counters, frame percentiles, Chrome-trace export |
| `mua-compute` | L3 | **working** | Compute device abstraction, CPU reference backend |

## Assets: `mua-vfs` and `mua-asset`

Importing a file is [`assets`](https://github.com/MUAEngine/assets)' job —
formats change on somebody else's schedule, so they live outside the core.
These two crates are what happens afterwards.

**`mua-vfs`** gives several sources one path space. Mounts are searched in
**reverse** registration order, so the most recent wins: mount the base
content, mount a patch or a mod on top, and a file in both resolves to the
override. First-mount-wins would make an override impossible without
unmounting.

Its paths are not filesystem paths. `..` is **rejected rather than resolved**,
absolute paths and drive letters are refused, and after joining, the resolved
path is checked to still be inside the mount — which is what stops a symbolic
link leading out of it. This is not tidiness: a game that loads a path from a
save file, a level, a mod manifest or a network message is one `../../` away
from reading whatever the process can read. There is a test with a real
symlink.

**`mua-asset`** stores what the loaders produce:

| Decision | Why |
|----------|-----|
| One `Assets<T>` per type, no type-erased registry | A mesh store holds meshes, so the type is known at compile time — [ADR-0009](https://github.com/MUAEngine/docs/blob/main/adr/0009-compile-time-polymorphism.md)'s own test. Erasure buys a prettier call at the cost of a downcast on every access |
| `Handle<T>` is reference-counted; `WeakHandle<T>` is `Copy` | A component wants a `Copy` field, not an ownership claim. The level owns the asset, not each entity that draws it |
| Dropping the last handle does **not** free the asset | `collect()` does, when called. Otherwise the frame where one level unloads before the next loads becomes a reload of everything they share |
| A failed reload **keeps the old asset** | Saving a broken file must not make the thing vanish from the running game, which is exactly when hot reload would be least welcome. The error is reported and the next save is tried |
| Reloading follows dependencies | A model whose texture changed has not changed itself; reloading only the texture would leave the model holding the old one |
| Stamps are modification time **and** size | A file written twice inside one filesystem timestamp tick is routine, and its size usually differs |
| Results come back in path order | Hash iteration order is unspecified, and anything built from the list must be reproducible (NFR-06) |

```rust
let handle = meshes.load(&vfs, &GltfLoader, "models/car.gltf")?;
// ... later, once a frame or on a timer:
for change in meshes.reload_changed(&vfs, &GltfLoader) {
    match change.error {
        None => log::info!("reloaded {} ({} changed)", change.path, change.trigger),
        Some(e) => log::warn!("{} still broken: {e}", change.path),
    }
}
```

## Measurement: `mua-profile`

Built before it was needed, on purpose. Retrofitting a profiler into a grown
engine means instrumenting a hundred call sites at the moment you can least
afford the churn — and until then every performance question is answered with an
opinion.

```rust
let _scope = profile::scope("physics.step");      // ends when dropped
profile::counter("render.draw_calls").add(12);    // registered once, then lock-free
let report = profile::end_frame();
println!("{}", report.summary(10));
profile::write_chrome_trace("trace.json")?;       // chrome://tracing, Perfetto
```

| Decision | Why |
|----------|-----|
| Every timing keeps a **histogram**, not a mean | A mean of 14 ms sounds fine and can contain a 60 ms stall every second. **The 1% low is the number a player feels**, and you cannot recover a percentile from a mean |
| Log-spaced buckets, 1.3 KB fixed | Keeping samples is exact and unbounded; a reservoir is bounded and non-deterministic. Buckets are bounded, deterministic, and wrong by a *known* fraction of the value |
| A percentile returns the bucket's **upper** edge | A budget check should fail on the pessimistic reading, not pass on the optimistic one |
| Hot-path writes are **thread-local**; merged once at `end_frame` | Nothing takes a lock while a frame is running |
| Names are `&'static str` | A profiler that accepts `String` invites `format!` on the hot path, where the formatting costs more than the thing being measured |
| Counters report the **per-frame delta** | A lifetime total grows forever and says nothing about this frame |
| Trace events are **dropped and counted** when the ring fills | A profiler that allocates mid-frame causes the stall it is measuring |
| Off by default; one relaxed atomic load when off | A shipped build pays for it once per scope and nothing else |

Writing the multi-threaded test taught the obvious thing the hard way: the
guard records **on drop**, so a worker that ends its frame while its scope is
still open loses the measurement. The test says so now.

## The four invariants this repository exists to uphold

1. **Data is separate from behaviour.** Components are plain data — no methods,
   no vtable, no inheritance.
2. **Subsystems communicate by command, not by call.** `core` never calls into
   `render`; it appends to a command stream.
3. **Ownership is explicit and single.** Sharing is by generational handle,
   never by raw pointer. A stale handle resolves to `None`.
4. **No feature may exist on only one backend.**

Reasoning: [ADR-0006](https://github.com/MUAEngine/docs/blob/main/adr/0006-ecs-core-with-oop-seams.md).

## Build

```bash
make doctor   # what this machine can build
make          # debug build
make test
make bench
make ci       # the gate — run before pushing
```

Requires the [`build`](https://github.com/MUAEngine/build) repository as a
sibling directory. [`bootstrap.sh`](https://github.com/MUAEngine/claude) sets
that up.

## Status

**141 tests, zero clippy warnings, `make ci` passing.**

Working: math with compile-time size assertions, arena allocation, generational
handles, archetype entity storage with swap-remove, parallel-for over columns,
fixed-timestep accumulation, and deterministic procedural generation.

Not yet written: deferred structural change via command buffers, a real
work-stealing scheduler with dependency edges, the asset system, and the
compute abstraction.

### Measured, not claimed

From [`samples/spin`](https://github.com/MUAEngine/samples/tree/main/examples/spin),
1 M entities on a 16-core machine:

| | |
|---|---|
| Spawn, batched | 109 ns/entity |
| Transform + rotate, single thread | 19.7 ms/tick |
| Transform + rotate, 15 workers | 5.4 ms/tick (3.59× speedup) |

**The single-threaded path misses the 4 ms simulation budget by 4.9×.** That is
recorded in the
[performance model](https://github.com/MUAEngine/docs/blob/main/analysis/06-performance-model.md#first-measurements--2026-12-27)
and the budget has deliberately **not** been relaxed to match it.

## `unsafe` policy

`unsafe` is permitted in this repository only in allocator implementations and
SIMD intrinsic wrappers. Every block carries a `// SAFETY:` comment stating the
invariant that makes it sound.

Current audited list — **one** block, in
[`mua-mem/src/arena.rs`](crates/mua-mem/src/arena.rs), where the arena hands out
a typed slice over its own byte buffer. Every other crate here is
`unsafe`-free. See [coding standards](https://github.com/MUAEngine/docs/blob/main/design/coding-standards.md).

## Documentation

[Architecture](https://github.com/MUAEngine/docs/blob/main/analysis/04-architecture-overview.md) ·
[Performance model](https://github.com/MUAEngine/docs/blob/main/analysis/06-performance-model.md) ·
[Requirements](https://github.com/MUAEngine/docs/blob/main/analysis/03-requirements.md) ·
[ADRs](https://github.com/MUAEngine/docs/blob/main/adr/README.md) ·
[Contributing](https://github.com/MUAEngine/docs/blob/main/CONTRIBUTING.md)
