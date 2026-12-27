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

## Planned crates

| Crate | Layer | What |
|-------|-------|------|
| `mua-math` | L2 | SIMD vectors, matrices, quaternions, affine transforms, with scalar fallback |
| `mua-mem` | L2 | Arena, pool and stack allocators; per-subsystem budgets; leak reporting in debug |
| `mua-core` | L2 | Archetype ECS, work-stealing job system, frame graph, time |
| `mua-assets` | L2 | Load, reference-count, hot-reload, dependency resolution; virtual filesystem |
| `mua-compute` | L3 | Compute device abstraction over CUDA and RHI-compute |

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

**Scaffold. No code yet.** This README describes the design, which is recorded
in [`docs`](https://github.com/MUAEngine/docs/blob/main/README.md); the implementation begins with the
[`2027.01` milestone](https://github.com/MUAEngine/docs/blob/main/analysis/08-roadmap.md) — arena allocator, SIMD math,
generational handle table, minimal archetype ECS, and the job pool, measured by
`bench-ecs` and `bench-jobs`.

Stating this plainly rather than aspirationally is a
[documentation standard](https://github.com/MUAEngine/docs/blob/main/design/documentation-standards.md): an
aspirational README is a lie with a build badge.

## `unsafe` policy

`unsafe` is permitted in this repository only in allocator implementations and
SIMD intrinsic wrappers. Every block carries a `// SAFETY:` comment stating the
invariant that makes it sound. The audited module list will be maintained here
as code lands. See [coding standards](https://github.com/MUAEngine/docs/blob/main/design/coding-standards.md).

## Documentation

[Architecture](https://github.com/MUAEngine/docs/blob/main/analysis/04-architecture-overview.md) ·
[Performance model](https://github.com/MUAEngine/docs/blob/main/analysis/06-performance-model.md) ·
[Requirements](https://github.com/MUAEngine/docs/blob/main/analysis/03-requirements.md) ·
[ADRs](https://github.com/MUAEngine/docs/blob/main/adr/README.md) ·
[Contributing](https://github.com/MUAEngine/docs/blob/main/CONTRIBUTING.md)
