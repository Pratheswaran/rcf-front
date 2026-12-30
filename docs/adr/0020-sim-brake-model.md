# ADR-0020: AEB braking in simulation uses a first-order brake model, not CARLA's brake physics

- **Status:** Accepted
- **Date:** 2026-12-30

## Context
First object-level AEB run (stopped lead vehicle, 50 km/h target, CARLA brake pedal driven by the requested
deceleration): no collision, 1.9 m short, but the car reached 25.8 m/s2. CARLA's brake map was then measured
(`tools/carla/run_brake_map.sh`, Lincoln MKZ, braking from 13.7 m/s to a stop with a fixed pedal):

| Pedal | Decel at 8-14 m/s | 3-8 m/s | below 3 m/s | Peak | Stop distance |
|---|---|---|---|---|---|
| 0.2 | 4.06 | 6.5 | n/a | 26.69 | 17.5 m |
| 0.4 | 4.89 | 11.54 | n/a | 23.54 | 14.8 m |
| 0.6 | 5.51 | 8.39 | 26.23 | 26.74 | 13.1 m |
| 0.8 | 6.36 | 8.16 | 23.71 | 24.68 | 12.3 m |
| 1.0 | 7.46 | 8.35 | 22.8 | 24.46 | 10.8 m |

(m/s2.) At speed the pedal acts roughly proportionally but reaches only 7.5 m/s2; jumps to 13-15 m/s2
occur near 10.5 and 7 m/s at every pedal (consistent with gearbox downshifts); below about 5 m/s every
pedal gives 20-27 m/s2, far above what tyres on dry asphalt deliver (about 9-10 m/s2). CARLA's vehicle
physics is not usable for stopping distances.

A first speed-override version set the speed from the measured speed minus the model deceleration; CARLA's
in-tick slowing (engine braking with the throttle closed) accumulated: 2.2 m/s2 median deviation, about
twice the modelled slowing during partial braking.

## Decision
1. During AEB braking the simulation driver does not use CARLA's brake pedal. The deceleration follows the
   AEB request through a first-order lag (time constant **0.2 s**) capped at **9.5 m/s2**; the model keeps
   its own speed, which is imposed on the CARLA vehicle every tick (steering stays with the controller).
2. Every run reports the deviation of the actual from the model speed; a run is valid only if it is small
   (first valid run: 0.002 m/s median, 0.37 m/s maximum).
3. The 0.2 s and 9.5 m/s2 are **assumptions** (typical brake build-up and dry-asphalt limit), not
   measurements. AEB conclusions must hold under a sensitivity sweep (weaker and slower braking), not only
   at the nominal values.
4. The speed controller uses conditional integration (no overshoot; measured 0.16-0.20 m/s below target),
   and every scenario checks the test speed against the FMVSS 127 tolerance of +-1.6 km/h.

## Consequences
- First valid result, stopped lead vehicle at 49.84 km/h: no collision, **stopped 0.26 m short**; FCW at
  30.4 m, partial braking at 16.6 m, full braking at 8.9 m and 11.9 m/s (TTC 2.35 / 1.33 / 0.85 s).
  Earlier margins were artefacts: 3.4 m in the Week 10 unit test (instant 9 m/s2), 1.9 m with CARLA's
  brake physics.
- The fixed-TTC full-braking trigger (1.0 s) scales linearly with speed while the stopping distance scales
  with its square, so the margin at 50 km/h is close to zero and above it the demo AEB is expected to fail
  the FMVSS 127 lead-vehicle requirement (no collision up to 80 km/h). To be quantified by a speed sweep
  before any change to the AEB logic.

## Alternatives considered
- **Tune CARLA's vehicle physics (gears, brake torque):** rejected; unvalidated and still game physics.
- **Disable physics and move the car kinematically:** rejected; the vehicle signals come from CARLA's
  vehicle state, which a kinematic actor does not provide reliably.
- **Use CARLA's brake physics with a 'realistic' pedal map:** rejected; no pedal stops the low-speed peaks.
