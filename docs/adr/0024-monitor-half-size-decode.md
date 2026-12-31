# ADR-0024: The safety monitor decodes the camera at half size

- **Status:** Accepted
- **Date:** 2026-12-30

## Context
The ICD planned 3 ms per frame for safety_monitor; the Week 11 replay measured 22-24 ms. The node decoded the full
1600x900 JPEG and resized it Pillow-exact to 800x448, a second full decode next to fusion_trt's (the monitor reads
the raw image on purpose: freedom from interference with the monitored chain). Offline benchmark
(`monitor_bench`, 200 real nuScenes JPEGs, one thread, no other load): full decode 4.11 ms + antialiased resize
6.77 ms + checks 1.04 ms = **11.92 ms**; libjpeg's scaled decode at 1/2 (800x450, Pillow `Image.draft`)
2.29 ms + resize to 800x448 1.21 ms + checks = **4.54 ms**.

The half-size image is not the same image, so `tools/eval/monitor_decode_study.py` checked first:
C++ = Pillow bit-identical for both pipelines on 200 of 200 real images; on 3,000 keyframes spread over trainval
the camera metrics moved little (sharpness median 1.5 %, max 6.4 %; the others below 1 %) and **1 of 3,000
per-frame decisions changed** (a night frame, NOMINAL -> DEGRADED on the dark-block share); no camera-lost decision
changed. Pre-registered rule: switch if bit-identical and at most 1 % of decisions change, none of them camera lost.

## Decision
The node decodes with `decode_scale` = 2 (parameter; 1 = full decode) and resizes the 800x450 image Pillow-exact to
800x448. The replay checker builds its Python reference the same way (`--decode-scale`, default 2).

## Consequences
- Fault campaign (scene-0061, 7 faults): C++ = Python 7/7, detections unchanged (6/7 within 300 ms, 50 % blockage
  1,389 ms), 0 false alarms; monitor processing in the replay **13.3-13.5 ms median** (was 22-24 ms; the replay
  shares the CPU with the Python checker, which decodes every frame too). Prediction 9-10 ms was wrong.
- The 3 ms budget is still missed; the ICD now states the measured values (4.5 ms clean, 13.4 ms in replay) instead
  of the plan figure. Below this needs hardware decoding (nvJPEG / the SoC's JPEG unit) or a camera that delivers a
  small image, not more CPU tuning.
- Found while preparing the decision: the monitor thresholds were calibrated on the training cache images (resized,
  then re-saved as JPEG), not on the node's image pipeline (neither the old full decode nor the new half-size one).
  The planned "recalibrate on the new image" would therefore fix nothing specific; the open item is to calibrate on
  the node's own pipeline (`calibrate_monitor.py` reading raw JPEGs with the node's decode).
- The temporal blockage studies (ADR-0023) used the full-decode image; the half-size image changes tile means by
  far less than the 0.5 grey-level limit's margin, but they were not re-run.

## Alternatives considered
- **Reuse fusion_trt's decoded image:** rejected; the monitor must not depend on the chain it monitors.
- **Decode at 1/4 (400x225) and check on that:** not chosen; every threshold and the 8 x 14 tile grid were set on
  800x448, a larger change than this one for a further ~1 ms.
- **Keep the full decode and re-baseline the budget:** not needed; the measurement met the switch rule.
