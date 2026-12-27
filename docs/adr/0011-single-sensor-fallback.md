# ADR-0011: Handle total single-sensor loss with a monitored fallback path, not one fused model

- **Status:** Accepted (implementation and verification: Week 6 part 2)
- **Date:** 2026-12-26

## Context
The robustness matrix (`tools/eval/robustness_matrix.py`, 602 validation frames, see the Week 6 report)
showed that the Week 5 fusion model (run B) goes blind without its camera: mAP 0.004, while a
radar-only model on the same frames reaches 0.112. Fusion was a single point of failure on the camera.

Degradation-aware training (reliability gate + modality dropout + corruption augmentation) fixed most
of this. The fine-tuned model (run D) is the best model on clean data (0.364 on the subset, 0.375 on
the full validation split) and keeps working without a sensor, but it settles at about 91-93 % of the
dedicated single-sensor models:

| Sensor lost | Run D | Dedicated single-sensor model |
|---|---|---|
| Camera | 0.102 | radar-only 0.112 |
| Radar | 0.164 | camera-only 0.176 |

Two differently trained runs (from scratch, fine-tuned) land at the same ratio, so more training is
unlikely to close the gap. REQ_SYS_012 ("retain 80 % of nominal mAP") also cannot be met for a total
loss: radar alone only reaches about 31 % of fused performance.

## Decision
1. **Partial degradation** (blur, glare, clutter, dropout, misalignment ...) is handled inside the fused
   model (run D). REQ_SYS_012 applies to these conditions only.
2. **Total loss of one sensor** is detected by the safety monitor (black or frozen frame, no radar
   detections, missing messages) and handled by switching to the corresponding single-sensor model,
   which is kept as a fallback path (radar-only: 1.8 M parameters, about 2 % of the fusion compute).
3. While on a fallback path the system is in a degraded mode (REQ_SYS_015: published mode, AEB
   consumer restricted to warnings). The function becomes unavailable only when both perception
   sensors or the ego-motion input are lost (REQ_SYS_016).
4. New requirement REQ_SYS_017 captures the fallback behaviour; REQ_SYS_012 and REQ_SYS_016 are
   reworded accordingly.

## Consequences
- By construction, performance after a total sensor loss is never below the surviving sensor's
  dedicated model; to be verified end-to-end (detection latency of the monitor + fallback mAP).
- Extra cost: one more small network in memory and a switch in the perception node.
- The gate map of run D (per-cell sensor trust) is a candidate learned health signal for the monitor,
  beside the explicit checks.

## Alternatives rejected
- **Keep training the single fused model** until it matches the single-sensor models: two runs show a
  stable ceiling; it would cost GPU days with no guarantee.
- **Declare the function unavailable on any sensor loss:** simplest, but throws away a working radar
  (or camera) path and makes the system less available than needed.
- **Weaken REQ_SYS_012 to an average over conditions:** hides the worst case, which is what matters
  for safety.
