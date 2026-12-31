# ADR-0022: Full braking from the required-deceleration rule only for objects confirmed in path

- **Status:** Accepted
- **Date:** 2026-12-30

## Context
ADR-0021 added full braking when the effective required deceleration reaches 6 m/s2; at 80 km/h that rule acts
from about 54 m. Its open risk (nuisance at highway speed) was tested with two FMVSS 127 false-activation style
scenarios in the object-level CARLA SIL (`tools/carla/run_false_activation.sh`): **pass-through** (two parked
cars 4.5 m apart between their closest wheels, the ego drives between them) and **adjacent slow** (a slow car in
the next lane). The criterion follows S5.3 / S9.3: no automatic braking >= 0.25 g; FCW is allowed; the test ends
when the vehicle stops or passes the objects (the "driver" releases the accelerator 0.5 s after FCW).

Result with ADR-0021: adjacent slow PASS at 70 / 80 km/h; pass-through 70 km/h FCW only (PASS); **pass-through
80 km/h FULL_BRAKE 9 m/s2 (FAIL)**, repeatable. TTC-only logic: FCW only. Town04 is curved (radius about
140-200 m) at the test site; the AEB predicts the path as a circle from the current yaw rate. A 10 % curvature
mismatch moved the predicted path about 1.3 m at 60 m and put a parked car 2.03 m from the path centre, inside
the 2.05 m limit. At 70 km/h the predicted path even ran through a parked car (0.06 m offset at 64 m).

How wrong is constant-curvature path prediction on real drives? nuScenes CAN pose, 979 streams, every 0.5 s
above 30 km/h (`tools/eval/path_prediction_error.py`). 95th percentile lateral error, all samples:
0.73 / 1.95 / 3.94 / 6.98 / 10.8 m at 20 / 30 / 40 / 50 / 60 m. Above 50 km/h (about 200 samples per distance):
0.31 / 0.71 / 1.35 / 2.43 / 3.79 m. A steady curvature over the last second did not reduce the error. The error
grows with distance squared and matches a curvature error of about 0.002 1/m (p95) or 0.0015 1/m (p90). The
pre-registered predictions were wrong: 0.7-1.2 m at 40 m and 1.5-3 m at 60 m for all samples.

## Decision
1. An object is **confirmed in path** if |lateral offset from the predicted path| + 0.5 x `path_curv_unc` x x^2
   <= corridor half width + half the object width. Only confirmed objects can trigger FULL_BRAKE through the
   required-deceleration rule. For an object in path but not confirmed, the rule gives FCW plus **pre-braking at
   2.0 m/s2**, below the 0.25 g (2.45 m/s2) false-activation limit. The TTC thresholds are unchanged;
   `use_path_uncertainty=false` reproduces ADR-0021 exactly. Python reference = C++ node (parameters
   `use_path_uncertainty`, `path_curv_unc`, `decel_prebrake`).
2. **`path_curv_unc` = 0.0015 1/m (p90).** Pre-registered acceptance: both false-activation scenarios PASS at
   70 / 80 km/h; stopped-lead sweep 21/21 with >= 1.0 m; replay campaign brakings <= 2x.

## Consequences
- Tested values (80 km/h, stopped lead; pass-through):

  | Setting | Stopped lead, worst variant at 80 km/h | Pass-through 70 / 80 km/h |
  |---|---|---|
  | ADR-0021 | 9.65 m | 80 km/h full braking (FAIL) |
  | 0.002 (p95) | **collision, weak brake, 17.7 km/h** | PASS |
  | 0.0015 (p90) | 0.38 m (first run), 1.31 m (final run) | PASS |

  0.0015 is the only value tested that met both FMVSS 127 checks. It was the pre-declared fallback; the first
  0.0015 run missed the 1.0 m criterion at 80 km/h (weak brake, 0.38 m), so the choice is made in the open, not as
  a clean pass.
- Final run with the default: stopped lead **21 of 21 stopped**, smallest gap 3.38 m within the ODD (20-70 km/h,
  REQ_SYS_018) and 1.31 m at 80 km/h (nominal 2.02, slow 1.31, weak 1.48 m). False activation **4 of 4 PASS**,
  peak model deceleration 1.8 m/s2 (pass-through 80 km/h, pre-braking), no reaction in the adjacent-lane runs.
  Replay campaign: 1 warning / 1 braking, unchanged; C++ = Python in 150/150 scenes.
- At 80 km/h the margin varied between 0.38 and 1.48 m between two identical runs (CARLA traffic and timing):
  single runs at the edge are not repeatable to better than about 1 m.
- Cost: at 70-80 km/h full braking starts at 27-34 m instead of 41-54 m, because the own lead car on the curve
  also appears 0.8-1.1 m off the predicted path centre. The same path error causes both the false activation
  and the late braking; the gate only shifts the balance.
- New requirement REQ_SYS_019 / TEST_SYS_019; TEST_SYS_018 re-run with this default.
- Known limitation: the p90 basis accepts a larger tail risk than p95, and the evidence is one curved road.
  The real fix is long-range path prediction from road or lane geometry (production systems use lane markings
  or maps beyond about 30 m); planned after v1.0.

## Alternatives considered
- **Brake only while the curvature is steady:** rejected by data; steadiness did not reduce the error above 50 km/h.
- **Uncertainty margin from p95 (0.002):** rejected after a collision at 80 km/h with the weak brake.
- **Keep ADR-0021 and accept the nuisance braking:** rejected; full braking for parked cars at the roadside
  violates S5.3 and can cause rear-end collisions.
- **Limit the required-deceleration rule to short range:** rejected; at 80 km/h full braking from 35 m cannot
  stop the car (needs about 11 m/s2).
