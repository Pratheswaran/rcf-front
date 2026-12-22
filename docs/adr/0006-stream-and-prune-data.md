# ADR-0006: Stream-and-prune data pipeline

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
The full nuScenes trainval set is about 300 GB; the Linux partition is about
179 GB in total. The project needs only the front camera, the front radar,
annotations, CAN data and sparse depth targets.

## Decision
Stream each dataset archive and extract only the required channels; convert
lidar keyframes to sparse depth targets and discard the lidar. Never store the
full raw dataset. Raw downloads and cold data live on the external DATA disk.

## Consequences
- The processed nuScenes-front subset fits in about 20 GB.
- The pipeline must be reproducible from a single command because raw data is not kept.
- A disk-budget check fails the data build if free space drops below 15 GB.

## Alternatives considered
- **Download everything:** rejected; does not fit.
- **Keyframe-only blobs:** rejected; radar multi-sweep accumulation needs the sweeps.
