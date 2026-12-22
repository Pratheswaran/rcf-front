# ADR-0008: Reduced Linux disk budget (about 179 GB)

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
Windows could shrink C: by only about 179 GB: the NTFS `$Mft::$BITMAP`
metadata cannot be moved while Windows is running, and BitLocker ruled out
offline partition tools. The original plan assumed about 300 GB.

## Decision
Tighten the data budget to about 167 GB with about 12 GB of headroom, and use
the external 923 GB DATA disk for cold storage (raw downloads, old checkpoints,
archived recordings). Training never reads directly from the external disk.

## Consequences
- Docker images, replay bags and checkpoints need regular pruning.
- The disk-budget check threshold is 15 GB.

## Alternatives considered
- **Offline partition tools:** rejected; risky with BitLocker at the time of partitioning.
- **Repurpose the 26 GB ASUS RESTORE partition:** kept as a fallback; it removes the local factory reset.
