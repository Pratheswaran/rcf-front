# ADR-0001: Front-sector scope (one camera + one front radar)

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
Full 360° perception (6 cameras, 5 radars) multiplies data volume, training
time and GPU memory by roughly six. The development machine has 8 GB of VRAM
and about 179 GB of disk for Linux. Production AEB/ACC functions use a forward
camera plus a forward radar.

## Decision
Perceive only the forward sector: one front camera and one front radar,
about ±32° azimuth and 0-50 m range.

## Consequences
- Training fits in 8 GB VRAM and the processed nuScenes subset fits in about 20 GB.
- The system maps directly onto the production FCW/AEB/ACC sensor set.
- Cut-in and crossing traffic from wide angles is outside the perception zone (documented in the ODD).

## Alternatives considered
- **360° BEV fusion:** rejected; exceeds compute and storage budgets.
- **Radar-only or camera-only:** rejected; fusion and degradation handling are the core of the project.
