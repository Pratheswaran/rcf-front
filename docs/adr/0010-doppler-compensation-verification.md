# ADR-0010: Verify Doppler compensation by stationary-target residual, not against the dataset

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
REQ_SYS_005 was first verified against nuScenes' own compensated radar velocities
(`vx_comp`, `vy_comp`). Our compensation disagreed with them by 0.138 m/s RMS (FAIL).
A diagnostic (`tools/ego/radar_comp_diagnostic.py`, nuScenes-mini) found:

- The dataset's compensation *does* include the lever arm (lateral slope 0.99) and uses the
  right speed scale (1.002). The first hypothesis (dataset ignores the lever arm) was **rejected**.
- Label-free test: after compensation, stationary detections should read ~0 m/s.
  Residual RMS: **ours 0.087 m/s**, **dataset 0.183 m/s**. The dataset's values are the noisier ones.
- Timing: the localisation reference lags the radar by about 110 ms and the wheels by about 70 ms;
  wheel messages lag the radar by about 30 ms (consistent: 30 + 70 ≈ 110). A compensation built
  from a lagged ego velocity produces errors during acceleration and turning, which matches the
  loop-shaped (hysteresis) pattern in the dataset's implied velocity.

## Decision
Verify REQ_SYS_005 by the stationary-target residual (RMS ≤ 0.1 m/s while moving), recorded as
TEST_SYS_005. The dataset's compensated values remain a sanity check, not ground truth.

## Consequences
- REQ_SYS_005 passes on nuScenes-mini (0.087 m/s); confirm on the full validation split.
- The localisation speed is also a lagged reference: speed KPIs against it are pessimistic during
  acceleration. Future speed KPIs should allow a fitted time offset or use radar as a cross-check.
- Open item: radar speed reads about 1% above the reference at 12–15 m/s; investigate (mount pitch,
  Doppler scale, reference scale).

## Alternatives considered
- **Keep the dataset comparison:** rejected; it would penalise a compensation that is measurably better.
- **Relax the threshold to 0.15 m/s:** rejected; it hides the cause instead of fixing the method.
