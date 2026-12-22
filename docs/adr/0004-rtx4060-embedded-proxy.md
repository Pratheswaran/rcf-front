# ADR-0004: RTX 4060 Laptop GPU as an embedded compute stand-in

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
No automotive SoC (for example NVIDIA Jetson Orin) is available. Embedded
deployment still needs to be demonstrated with measurable constraints.

## Decision
Benchmark on the RTX 4060 under enforced embedded-style budgets: batch size 1,
a process VRAM cap of 1.5 GB, CPU limited to 4 cores via Docker, fixed power
profile, and locked GPU clocks where the laptop allows it.

## Consequences
- All reported latencies are measured on the RTX 4060 and labelled as such.
- Any Jetson Orin figure is reported only as a clearly labelled projection.
- Engine build scripts stay parametric so they rerun unchanged on Orin when access becomes available.

## Alternatives considered
- **Buy a Jetson Orin:** rejected for budget reasons (zero-hardware-purchase constraint).
- **Report desktop GPU numbers without constraints:** rejected; not representative of automotive targets.
