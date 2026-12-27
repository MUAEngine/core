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
| `mua-assets` | L2 | planned | Load, reference-count, hot-reload, virtual filesystem |
| `mua-compute` | L3 | planned | Compute device abstraction over CUDA and RHI-compute |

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
