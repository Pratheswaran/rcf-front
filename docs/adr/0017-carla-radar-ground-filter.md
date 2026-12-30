# ADR-0017: Remove road-surface returns from the simulated radar

- **Status:** Accepted (adds rule 9 to ADR-0016)
- **Date:** 2026-12-30

## Context
Drawing the recorded CARLA radar detections into the camera image (`tools/carla/bag_to_gif.py`) showed
the geometry is right (far returns sit on the end barrier, near ones on the wall), but many returns lie on
the empty road surface. The radar is 0.6 m high with a 10 deg vertical opening, so its lower rays hit the
asphalt from about 7 m ahead (closest detection 6.8 m). A real automotive radar removes these returns in its
own processing; nuScenes front radar detections are mostly objects.

Height above the road of the 27,284 detections in the 30 s Town04 recording (213 scans,
`tools/carla/radar_height_study.py`):

| Height above road | Share |
|---|---|
| < 0.1 m | 49.8 % |
| < 0.2 m | 53.1 % |
| < 0.3 m | 56.7 % |
| < 0.5 m | 65.7 % |

The road returns form a tight cluster at road level. Without the returns below 0.2 m, 60.1 detections per
scan remain, against a median of 62 in nuScenes (v1.0-mini). The recording had no other traffic.

## Decision
9. The adapter drops radar detections less than **0.2 m above the road**, computed from the radar's
   mounting height and the detection's height in the vehicle frame (flat-road assumption).
10. ADR-0016 rule 6 changes from "tune the radar density" to "check it": every scenario report records
    detections per scan before and after the filter; the radar's `points_per_second` is changed only if
    the filtered median moves far from 62.

## Consequences
- Simulated radar no longer shows the road as hundreds of stationary obstacles in the ego lane, which would
  otherwise distort false-activation (AEB) results.
- On slopes, road returns far ahead can lie above or below the 0.2 m cut; the per-scan counts in the
  scenario reports show when this happens.
- Very low parts of real objects (below 0.2 m) are also removed; car bodies, bumpers and the 0.8 m concrete
  barriers are above the cut.

## Alternatives considered
- **Narrow the vertical field of view:** rejected; at 0.5 m mounting height even a 1 deg downward ray hits
  the road within about 30 m, so returns would remain, only further away.
- **Keep the returns:** rejected; half the detections would be road, which real radar data does not contain.
