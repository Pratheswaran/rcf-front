# ADR-0025: The C++ perception node switches to single-sensor engines on the monitor's fallback modes

- **Status:** Accepted
- **Date:** 2026-12-30

## Context
ADR-0011 decided that a total camera or radar loss is handled by a monitored fallback to the single-sensor model,
because the fused model with one input blanked is worse than the single-sensor baseline (Week 6: camera lost 0.102
vs radar-only 0.112, radar lost 0.164 vs camera-only 0.176; REQ_SYS_017). REQ_SYS_017 was verified in Python only:
the C++ safety monitor published FALLBACK_RADAR / FALLBACK_CAMERA, but `fusion_trt` always ran the fused engine, and
when the camera stream stopped it published nothing (it is triggered by images).

## Decision
1. **Engines:** the radar-only (RadarBaseline) and camera-only (CameraLSS) models get export wrappers sharing the
   fused model's static scatter code (`DeployableRadar`, `DeployableCamera`), are exported to ONNX (50/50 frames with
   identical detections each) and built as FP32 TensorRT engines. Full validation (6,019 frames): radar-only
   0.1229 = PyTorch (+0.01 pt), camera-only 0.1905 = PyTorch (-0.00 pt); activation memory 42 / 74 MB.
2. **Switching:** `fusion_trt` loads the optional `radar_engine` / `camera_engine` and follows the active mode on
   `/safety/health`: FALLBACK_RADAR -> radar-only (no JPEG decode), FALLBACK_CAMERA -> camera-only (an image whose
   radar features do not arrive within 0.2 s is processed alone), UNAVAILABLE -> empty object list, otherwise the
   fused engine. `DetectedObjectArray.model` states the path of every frame. Without the parameters, or without a
   monitor, the node behaves as before.
3. **Camera stream down:** `radar_preproc` references every new scan to its own time once no camera frame has
   arrived for 0.25 s (the monitor's watchdog timeout); `fusion_trt` processes such clouds with the radar-only engine.

## Consequences
- Fault replays of scene-0061 through ego_motion, radar_preproc, safety_monitor and fusion_trt with all three engines
  (`tools/replay/run_fallback_replay.sh`), every frame checked against the Python TensorRT runtime with the engine
  the node used: black frames and frozen image 37 radar-only frames, radar stream stop 37 camera-only frames, camera
  stream stop 40 radar-only frames (35 without an image; before: no output for the whole outage), blur stays on the
  fused model; node = Python with 0 unmatched detections in every fallback frame; processing unchanged (~24 ms).
- Every drive starts with about 7 camera-only frames: the monitor reports radar lost until the first radar features
  arrive (known since Week 11), and the node now acts on it. Correct reaction to the monitor, cautious at start-up.
- The node uses the latest monitor message when it processes a frame; monitor and fusion work on the same frame in
  parallel, so a switch can lag by about one frame. The replay check follows the node's own model field.
- Total GPU activation memory with three engines stays well under 300 MB (REQ_SYS_014 budget 1.5 GB).
- The single-sensor checkpoints are not frozen like the fused v0.2 model; their ONNX / TensorRT manifests in
  docs/06_model record their SHA-256.

## Alternatives considered
- **Fused engine with the lost input set to zero:** rejected; below the single-sensor baselines (ADR-0011).
- **Keep only the monitor's decision (degraded flag) without switching:** rejected; REQ_SYS_017 asks for a
  perception path using the remaining sensor.
- **A second radar-timed node for the camera-down case:** not needed; one cloud per scan from radar_preproc
  and the same node keep a single output topic.
