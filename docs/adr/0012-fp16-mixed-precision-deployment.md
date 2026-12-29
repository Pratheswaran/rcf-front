# ADR-0012: Deploy the fusion model as a mixed FP16 TensorRT engine ("fp16conv"), accepted by mAP, not by output equality

- **Status:** Accepted
- **Date:** 2026-12-29

## Context
TensorRT 11.5 removed the FP16/INT8 builder flags: networks are strongly typed, so the precision of
every layer is written into the ONNX graph (NVIDIA ModelOpt AutoCast). All engines below come from the
frozen model v0.2 and were measured on the RTX 4060 Laptop GPU (GPU compute, real inputs, batch 1).

| Engine | Converted to FP16 | Max heatmap diff (50 frames) | Same detections (5 cm) | Latency median | mAP full val (6,019) | Loss |
|---|---|---|---|---|---|---|
| PyTorch FP32 eager | - | reference | reference | 13.4 ms | 0.3762 | - |
| TensorRT FP32, TF32 off | 0 | 1.5e-4 | 50/50 | 8.63 ms | - | - |
| TensorRT FP32 (TF32 default) | 0 | 6.2e-2 | 50/50 | 7.78 ms | 0.3762 | +0.01 pt |
| AutoCast, random ranges | 233/348 | 7.17 | 15/50 | 3.00 ms | - | - |
| AutoCast, real-frame ranges ("fp16cal") | 214/348 | 11.9 | 27/50 | 2.98 ms | 0.3757 | +0.05 pt |
| Conv in FP16, arithmetic/index math in FP32 ("fp16conv") | 131/348 | 1.74 | 39/50 | **3.46 ms** | **0.3760** | **+0.03 pt** |

Findings:
- The TF32 experiment explained the FP32 engine's difference completely (1.5e-4 with TF32 off = ONNX Runtime).
- Excluding ScatterElements changed nothing: real-frame calibration already kept all scatters in FP32.
- Moving arithmetic, comparisons and index math (Floor, Div, Gather, Where, ...) to FP32 cut the worst
  output error 7x. Values there are small (below AutoCast's 512 range limit) but feed floor()/cell
  indices, where FP16 rounding moves a value into a neighbouring cell.
- "Identical detections" was far stricter than the requirement: every engine passes REQ_SYS_003
  (loss <= 1 mAP point); VRU recall at 0.1 FP/frame is 0.308-0.309 for all. A 1.4-point cyclist drop of
  fp16cal on the 602-frame subset shrank to 0.3 points on the full set (mostly sampling noise).

## Decision
- Deploy **fp16conv** (`tools/export/autocast_fp16.sh fp16conv`): 2.2x faster than TensorRT FP32,
  3.9x faster than PyTorch, no measurable mAP or VRU loss.
- Keep **fp16cal** documented as the faster option (-0.5 ms) if the latency budget tightens.
- Acceptance of any reduced-precision engine is mAP and per-class mAP on the full validation set plus VRU
  recall (`tools/export/eval_trt_map.py --stride 1`); raw output differences are a debugging signal only.

## Consequences
- fp16conv has 7x smaller worst-case output error than fp16cal. This margin is the reason to pay 0.5 ms:
  the clean-data mAP does not show how index-math rounding behaves under the SOTIF triggering
  conditions. Open item: run the robustness matrix on the TensorRT engines.
- The engine needs `libnvinfer_plugin` at runtime (ScatterElements with a reduction is a plugin); the C++
  node must register plugins before deserializing.
- ModelOpt runs in its own venv (it pins onnx 1.21 / numpy 2.x and would break nuscenes-devkit).
- AutoCast calibration with 32 frames exceeds 16 GB RAM (all node outputs are kept); 4 train frames are used.
- Engines are GPU- and TensorRT-version specific: rebuild per target, never commit them.

## Alternatives considered
- **Full FP16 via AutoCast defaults:** passes mAP but has the largest worst-case error; rejected as the default.
- **FP32 engine:** simplest and exact, but 2.2x slower; kept as the reference engine.
- **INT8 now:** TensorRT 11 needs explicit Q/DQ quantization (ModelOpt); deferred until the FP16
  baseline is in the C++ node.
