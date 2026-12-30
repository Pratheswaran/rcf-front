# ADR-0021: AEB demo escalates on the required deceleration, not only on a fixed time to collision

- **Status:** Accepted
- **Date:** 2026-12-30

## Context
Object-level SIL in CARLA (ADR-0019, brake model ADR-0020), stopped lead vehicle in the ego lane, no driver
braking, test speeds 20-80 km/h, three brake-model variants (nominal 0.2 s / 9.5 m/s2, slow build-up 0.3 s,
weak brake 8.0 m/s2), all test speeds within the FMVSS 127 tolerance of +-1.6 km/h
(`tools/carla/run_sweep_stopped_lead.sh`). With the Week 10 staging (FCW at TTC 2.6 s, partial braking
4 m/s2 at 1.6 s, full braking 9 m/s2 at 1.0 s) the demo AEB avoided the collision up to 40 km/h
(1.41-2.34 m short) and collided from 50 km/h in every variant (nominal: 6.2 / 23.4 / 35.2 / 46.6 km/h impact
at 50 / 60 / 70 / 80 km/h). A fixed TTC trigger scales linearly with speed while the stopping distance scales
with its square; the Week 10 unit test had hidden this by braking instantly at 9 m/s2 (3.4 m margin).
The 50 km/h case flipped between 0.26 m short and a 6.2 km/h impact between two runs: one 0.1 s frame of
decision timing is 1.4 m at that speed.

The AEB node also ignored the vehicle's front-bumper position (it always used the nuScenes vehicle's 3.4 m;
the simulated vehicle has 3.84 m), so in that sweep it saw the obstacle 0.44 m further away than it was.

## Decision
1. In addition to the TTC thresholds, the AEB enters FULL_BRAKE when the effective required deceleration
   a_eff = v_close^2 / (2 (gap - safety_gap - v_close x latency)) reaches **6 m/s2**, and FCW when it reaches
   **3 m/s2** (latency 0.5 s = confirmation + one frame + brake build-up; safety gap 1.5 m; de-escalation below
   0.8 x threshold). The rule can only make the AEB react earlier. Implemented identically in the Python
   reference and the C++ node (parameter `use_required_decel`, default **true**); C++ = Python in the
   closed-loop unit tests.
2. The node reads `ego_front_x` as a parameter; simulation runs pass the simulated vehicle's value.
3. Acceptance criteria were fixed before the change: no collision and a stopping gap of at least 1.0 m for
   all speeds and brake variants; nuisance brakings on the 150-drive replay campaign at most twice the rate
   of the previous default.

## Consequences
- Same sweep with the rule on (and the correct bumper position): **21 of 21 runs stopped**, smallest gap
  3.22 m (nominal 3.68 / 4.82 / 6.12 / 8.03 / 13.66 / 10.72 / 12.06 m at 20-80 km/h; slow 3.22-11.36 m;
  weak 3.58-10.98 m). 80 km/h is outside the ODD (REQ_SYS_016) and informative only. New requirement
  REQ_SYS_018 / TEST_SYS_018.
- Replay campaign (150 nuScenes drives, 35.1 min above 10 km/h, 2 Hz camera): 1 warning and 1 braking, the
  same as the previous default; C++ = Python and 0 offline-rerun mismatches for the recorded logic.
- Open risk: the campaign is urban and low-speed; it cannot show the nuisance rate at highway speeds, where
  the new rule acts earliest (full braking from about 41 m at 80 km/h). Needs higher-speed real drives or
  sensor-level false-activation scenarios (stationary roadside objects, overhead structures).
- Full braking now starts earlier and the partial stage is often skipped, so braking is harsher; accepted for a
  demonstration consumer, comfort tuning is out of scope.

## Alternatives considered
- **Larger TTC thresholds:** rejected; any fixed TTC is either too late at high speed or too early (nuisance) at
  low speed.
- **Required deceleration without the latency allowance:** rejected; the 0.25-0.55 s between a frame and
  full deceleration is exactly what the TTC-only logic lost.
- **Tune thresholds until the sweep just passes:** rejected; the sweep is a test, not a training set. The
  thresholds come from the achievable deceleration (headroom to 8 m/s2) and the system latency.
