Verification report: TensorRT deployment and the C++ perception chain (Week 9)
==============================================================================

:Question: can the frozen fusion model (v0.2) run as a production-style C++ / ROS 2 / TensorRT pipeline
           within its latency budget, without losing accuracy, and does the deployed pipeline see the same
           inputs the model was trained on?
:Code: ``perception/rcf/export``, ``tools/export`` (ONNX, TensorRT engines, verification, mAP acceptance),
       ``tools/eval/preproc_skew.py``, ``tools/eval/radar_skew.py``, ``perception/rcf/data/radar_features.py``,
       ``ros2_ws/src/rcf_fusion_trt`` (TensorRT runtime, decoder, image preprocessing, ``fusion_trt_node``),
       ``ros2_ws/src/rcf_radar_preproc`` (``radar_features``, camera-referenced node mode),
       ``tools/replay/check_fusion_trt.py``, ``tools/replay/check_radar_features.py``
:Platform: RTX 4060 Laptop GPU (8 GB), i7-13620H, TensorRT 11.5, CUDA 13.0, batch 1. A laptop, not an
           automotive SoC: absolute numbers are for this machine only (ADR-0004).
:Decisions: ADR-0012 (mixed FP16 engine "fp16conv", acceptance by mAP); ADR-0009 addendum (Docker image size with TensorRT)
:Requirements: REQ_SYS_003 (precision loss), REQ_SYS_006 (radar to camera time), REQ_SYS_001 (latency,
               partial), REQ_SYS_014 (memory, partial)

Summary
-------

.. list-table::
   :header-rows: 1

   * - Check
     - Data
     - Result
   * - ONNX export (opset 18) vs PyTorch
     - 50 real validation frames
     - identical detections 50/50; heatmap difference 1.75e-4
   * - TensorRT FP32 engine
     - 50 frames
     - 7.78 ms (TF32) vs PyTorch 13.4 ms; difference 6.2e-2 traced to TF32 (1.5e-4 without)
   * - **Mixed FP16 engine (fp16conv)**
     - full validation set, 6,019 frames
     - **3.46 ms; mAP 0.3760 vs 0.3762 (-0.03 pt), VRU recall unchanged -> REQ_SYS_003 PASS**
   * - C++ TensorRT runtime vs Python runtime
     - 5 real frames
     - within 40-63 % of a physical tolerance (score 0.025, position 5 cm); 3.70 ms incl. copies
   * - C++ decoder vs Python
     - 5 real frames + 5 synthetic cases (CI)
     - worst field difference 4.8e-7; engine + decoder 27/27 detections
   * - C++ image preprocessing vs Pillow
     - 20 real nuScenes JPEGs + 6 synthetic cases (CI)
     - **bit-identical** decode, resize and chain
   * - C++ radar features vs Python training recipe
     - 20 real frames (5,299 points) + 6 synthetic (CI); replay scene-0061
     - worst difference 7.9e-6; replay: selection and rcs/age/dyn_prop exact, position median 3.2 cm
   * - **Full C++ chain on replay** (ego_motion -> radar_preproc -> fusion_trt)
     - scene-0061, 223 images
     - **detections identical to the Python pipeline with the same inputs (1,579/1,579)**;
       latency median 24.1 ms, p99 27.9 ms (node budget 30 ms)
   * - Train/deploy input skew (measured cost of each deviation)
     - full validation set
     - see section 4: resize without antialiasing -0.48 pt, radar at scan time -1.96 pt, no dyn_prop
       -0.49 pt, causal radar -0.50 pt, dead-reckoned odometry -0.10 pt

1. TensorRT engine and precision
--------------------------------

**Export.** ``DeployableFusion`` wraps the frozen model with static operations (fixed 1,024 radar points
with a float mask, scatter-based BEV pooling) and the same weights. The torch.export-based exporter (opset
18) produced a 348-node graph; the legacy exporter failed.

**FP32 and TF32.** TensorRT accepted every operator, including ScatterElements with a reduction, which it
maps to a **plugin** (``libnvinfer_plugin``): every runtime other than trtexec must register the plugins
before loading the engine, and the C++ build needs ``libnvinfer-plugin-dev``. The FP32 engine differed from
PyTorch by 6.2e-2 in the heatmap; an engine built without TF32 differed by 1.5e-4 (as ONNX Runtime), so the
whole difference was TF32 (10 % faster, detections unchanged).

**FP16.** TensorRT 11 removed the FP16/INT8 builder flags: precision is written into the ONNX graph
(strongly typed networks) with NVIDIA ModelOpt AutoCast. ModelOpt downgrades onnx/onnxruntime and breaks
nuscenes-devkit (numpy 2), so it runs in an isolated environment (``tools/export/autocast_fp16.sh``).

.. list-table:: FP16 investigation (50 frames for differences, full validation set for mAP)
   :header-rows: 1

   * - Engine
     - FP16 nodes
     - Max heatmap diff
     - Same detections (5 cm)
     - Latency
     - mAP (6,019)
   * - AutoCast, random calibration
     - 233/348
     - 7.17
     - 15/50
     - 3.00 ms
     - -
   * - AutoCast, 4 real training frames ("fp16cal")
     - 214/348
     - 11.9
     - 27/50
     - 2.98 ms
     - 0.3757
   * - Conv in FP16, arithmetic and index math in FP32 ("fp16conv")
     - 131/348
     - 1.74
     - 39/50
     - **3.46 ms**
     - **0.3760**

Two hypotheses were tested and rejected: real-frame calibration did not fix the error, and forcing the
scatter operations to FP32 changed nothing (calibration had already kept them in FP32). Splitting the network
in two located the cause: **index arithmetic in FP16** (floor, division, gather on cell coordinates) moves
values into neighbouring cells. "Identical detections" turned out far stricter than the requirement: every
engine passes REQ_SYS_003. fp16conv is deployed for its 7x smaller worst-case error at a cost of 0.5 ms
(ADR-0012); its robustness under the triggering conditions is still to be measured.

2. C++ runtime, decoder and determinism
---------------------------------------

The C++ runtime (``TrtEngine``) reproduces the Python runtime within a **physical tolerance** (heatmap logit
0.1 = score change <= 0.025; regression 0.05 = 5 cm), not bit-exactly: **the engine is not
bit-reproducible**. The scatter plugin sums with GPU atomics in a run-dependent order, a following FP16 layer
can round such a sum to the neighbouring FP16 value, and the change spreads through the BEV backbone (in a
differing frame about 6 % of heatmap and 14 % of regression values change, all by small amounts; which frames
differ changes from run to run). Regression tests of this engine therefore use tolerances and detection-level
checks. A deterministic scatter would restore bit-reproducibility (open item).

The decoder (no TensorRT dependency, tested in CI) matches Python to 4.8e-7. A first comparison failed
because FP16 logits produce **equal scores** and ``torch.topk`` orders ties arbitrarily; detections are now
compared in a canonical order, and a synthetic golden case with ties guards it.

3. Image preprocessing
----------------------

The node receives the original 1600x900 JPEG; training images went through resize -> JPEG q90 -> resize.
Measured on the full validation set (``tools/eval/preproc_skew.py``, control row: the training steps redone
from the original JPEG give pixel difference 0 and the same mAP):

.. list-table::
   :header-rows: 1

   * - Preprocessing
     - mAP
     - Delta
     - Pedestrian AP
     - VRU recall
   * - training pipeline (reference)
     - 0.3762
     - -
     - 0.307
     - 0.308
   * - one antialiased resize from the original
     - 0.3773
     - +0.11 (noise)
     - 0.307
     - 0.308
   * - one plain bilinear resize, no antialiasing
     - 0.3714
     - **-0.48**
     - **0.294**
     - **0.302**

A plain bilinear resize (the default of most GPU kernels and OpenCV ``INTER_LINEAR``) costs pedestrian
accuracy, so the node uses a **bit-exact C++ port of Pillow's antialiased resize** and libjpeg-turbo
decoding; on 20 real images decode, resize and chain are bit-identical to Pillow (libjpeg-turbo 2.1.2 in the
node, 3.1.4 inside Pillow). On the 602-frame subset the antialiased resize had looked like -0.73 pt: noise.

4. Radar input: the training recipe in ROS 2
--------------------------------------------

The model was trained on radar built by the cache builder. ``tools/eval/radar_skew.py`` measures what each
possible deviation of a deployed node costs (image and model unchanged; control row: the recipe rebuilt from
the raw sweeps matches the cache exactly):

.. list-table:: Full validation set, 6,019 frames
   :header-rows: 1

   * - Radar input
     - mAP
     - Delta
     - Most affected
     - VRU recall
   * - training cache (reference)
     - 0.3762
     - -
     - -
     - 0.308
   * - causal scan selection (newest scan at or before the image)
     - 0.3712
     - -0.50
     - cyclist -1.6 pt
     - 0.310
   * - causal + dead-reckoned odometry (as the C++ chain)
     - 0.3703
     - -0.60
     - cyclist -1.5 pt
     - 0.308
   * - reference at the newest scan time (the Week 8 node)
     - 0.3566
     - **-1.96**
     - car -3.5 pt
     - 0.302
   * - dyn_prop missing (the Week 8 node)
     - 0.3713
     - -0.49
     - pedestrian -1.1 pt
     - **0.294**

* **The nuScenes keyframe radar scan is recorded about 36 ms after the camera image in 98 % of frames**
  (p95 +69 ms). Training therefore used radar from the future; a live system can only use scans up to the
  image (causal selection changes the scan in 96 % of frames).
* Wired in unchanged, the Week 8 radar node would have cost about 2.5 mAP points and failed REQ_SYS_003,
  while the FP16 engine costs 0.03.
* Fixed: ``radar_preproc_node`` (``reference:=camera``) publishes the model's 8 columns per camera image,
  referenced to the image time (**REQ_SYS_006**), with dyn_prop and velocities rotated into the camera-time
  frame. Replay vs the Python recipe: 222 clouds, 72,106 points, scan selection and rcs / age / dyn_prop
  exact, position median 3.2 cm, p95 13 cm (odometry instead of map poses; the full-set study measured
  3.6 cm and -0.10 pt for this).
* Accepted: causal selection (-0.50 pt) instead of waiting for the next scan (+36 to +69 ms latency).
  Fine-tuning on causal radar did not beat the frozen model (section 6).

5. The C++ perception chain on replay
-------------------------------------

``tools/replay/run_fusion_replay.sh`` replays scene-0061 (real-time) through ego_motion -> radar_preproc ->
fusion_trt. ``fusion_trt_node`` pairs image and radar by exact stamp, then decodes, resizes, runs the engine
and decodes detections.

.. list-table:: Detections with score >= 0.3, 223 images
   :header-rows: 1

   * - Comparison
     - Detections
     - Unmatched at 5 cm
     - Unmatched at 0.5 m
   * - A: fusion_trt vs Python pipeline with the node's radar input
     - 1,579 vs 1,579
     - **0**
     - **0**
   * - B: whole C++ chain vs Python with map-pose radar
     - 1,579 vs 1,577
     - 480
     - 168

.. list-table:: fusion_trt latency per image (replay, all nodes + replay player + checker on one laptop)
   :header-rows: 1

   * - Stage
     - Median
     - p99
   * - JPEG decode (CPU)
     - 9.5 ms
     - 10.9 ms
   * - Antialiased resize (CPU)
     - 9.8 ms
     - 12.3 ms
   * - TensorRT engine incl. copies
     - 4.4 ms
     - 4.8 ms
   * - Decode + publish
     - 0.6 ms
     - 1.3 ms
   * - **Total**
     - **24.1 ms**
     - **27.9 ms**

The CPU steps are 2-3x slower than measured alone (3.2 / 5.1 ms), because five processes share the CPU
during replay; the GPU engine is stable. CPU preprocessing is the bottleneck: GPU decoding (nvJPEG) and a
CUDA port of the integer resize are the next optimisation. GPU memory: engine activations 74 MB (PyTorch peak
203 MB); the full process footprint against REQ_SYS_014 is still to be measured.

6. Causal-radar fine-tuning
---------------------------

Question: does training on causal radar recover the 0.5 points that causal selection costs the frozen model?
``tools/data/derive_causal_cache.py`` copied the training cache and replaced only the radar with causal
radar (34,149 samples; the newest scan changed in 95.7 %); images, labels and validity masks are identical.
Run D was fine-tuned for 3 epochs (lr 1e-4, run D's augmentation recipe, best epoch by validation mAP) on
the causal cache (**run E**) and, as a control, on the original cache (**run E0**). Every model was scored
on both validation sets (``tools/eval/eval_cache_map.py``, 6,019 frames, mAP with VRU recall in brackets):

.. list-table::
   :header-rows: 1

   * - Model
     - Original radar
     - Causal radar (deployment)
   * - D (frozen v0.2)
     - **0.3762** (0.308)
     - **0.3712** (0.310)
   * - E: + 3 epochs on causal radar (best: epoch 1)
     - 0.3689 (0.313)
     - 0.3655 (0.309)
   * - E0: + 3 epochs on original radar (control, best: epoch 3)
     - 0.3577 (0.291)
     - 0.3523 (0.295)

* **The fine-tuning recipe itself degrades the model:** the control loses 1.9 points on both validation
  sets. Restarting the optimiser on a converged model with strong augmentation (dropout, corruptions) and
  lr 1e-4 perturbs it more than 3 epochs can repair. Run D therefore **stays the deployed model**.
* **Under the same recipe, causal training data is clearly better for deployment:** E beats E0 by
  1.3 points on causal radar (and by 1.1 on original radar), far above the GPU noise (about 0.01) and the
  typical seed-to-seed spread (about 0.3, not measured here). Training on present-only radar is the right
  direction; this recipe was the wrong vehicle for it.
* Open item, not pursued now: a full fine-tune from run B (the way D was made) on causal radar, or a much
  smaller learning rate. Expected gain is at most the 0.5 points; it does not change the REQ_SYS_003
  verdict.

7. Accuracy budget of the deployed chain
----------------------------------------

.. list-table::
   :header-rows: 1

   * - Source
     - Cost (mAP pt, full validation set)
     - Status
   * - Causal radar selection
     - -0.50
     - measured
   * - Dead-reckoned odometry
     - -0.10
     - measured
   * - Mixed FP16 engine
     - -0.03
     - measured
   * - Antialiased single resize
     - +0.11 (noise)
     - measured
   * - **Total (sum of parts)**
     - **about -0.6 -> REQ_SYS_003 PASS**
     - **estimated**: measured end-to-end only on one replay scene without full ground truth

8. Lessons
----------

* **Measure the requirement, not a proxy.** "Identical detections" and maximum output differences looked
  alarming for FP16 engines that lose 0.03-0.05 mAP points.
* **Never decide on a subset.** Three conclusions from the 602-frame subset reversed on the full set
  (fp16cal cyclist drop, antialiased resize, the size of the causal effect).
* **Most accuracy risk in deployment is around the model, not in it.** Input wiring (radar time reference,
  a missing feature, resize filter) mattered up to 60x more than the precision of the engine.
* **Controls make tables trustworthy:** every skew study has a row that redoes the training recipe and must
  reproduce the reference exactly; without the E0 control, run E would have read as "causal training costs
  0.6 points" instead of "the recipe costs 1.9, causal data recovers 1.3".
* **Integration details are invisible until C++:** the plugin dependency appeared in three places (runtime,
  Python, build); a lost build-file edit came from resetting a working copy with uncommitted work.

9. Limitations and open items
-----------------------------

* Replay covers one scene (scene-0061); the end-to-end accuracy is estimated from separately measured parts.
  Week 11 replay campaign: export the validation scenes and score the C++ chain against ground truth.
* Training results are single runs (one seed); GPU evaluation varies by about 0.01 pt between runs.
* The engine is not bit-reproducible (atomic scatter); deterministic scatter is open.
* fp16conv under the SOTIF triggering conditions (robustness matrix on the engine) is not yet measured.
* Latency is for a laptop GPU, not an automotive SoC; sensor-to-object latency (REQ_SYS_001) needs the full
  graph incl. tracker.
* INT8 (explicit Q/DQ quantisation in TensorRT 11) is not done.
* Detections are published as visualization markers; a typed object message (REQ_SYS_013) comes with the
  tracker.
