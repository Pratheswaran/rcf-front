Verification report: robustness to sensor degradation (Week 6, part 1)
======================================================================

:Question: what happens to perception when a sensor is degraded or lost, and can training fix it?
:Conditions: SOTIF triggering-condition catalogue (14 conditions, severities 1-5), see
             :doc:`../../01_safety/sotif_triggering_conditions`
:Data: every 10th nuScenes validation keyframe (602 frames), same seeded corruptions for every model
:Reproduce: ``tools/eval/robustness_matrix.py`` (about 3-5 min per model on the RTX 4060 Laptop)
:Decision: ADR-0011 (single-sensor fallback for total sensor loss)

Summary
-------

* **Finding:** the Week 5 fusion model goes blind when the camera is lost (mAP 0.004), although its radar
  still works and a radar-only model reaches 0.112. Fusion was a **single point of failure** on the camera.
* **Fix:** a per-cell reliability gate, modality dropout and corruption training. The fine-tuned model
  (**run D**) is the best model on clean data and keeps working without either sensor:
  **worst-case mAP 0.004 to 0.102** with no loss in any condition.
* **Remaining gap:** after total sensor loss run D reaches about 91-93 % of the dedicated single-sensor
  models (two runs show the same ceiling). Handled architecturally: monitor + single-sensor fallback
  (ADR-0011, :need:`REQ_SYS_017`): **PASS** in part 2, see
  :doc:`week6_monitor`.

.. list-table::
   :header-rows: 1

   * - Requirement
     - Test
     - Result (run D)
     - Verdict
   * - :need:`REQ_SYS_012` partial degradation, retain >= 80 % at severity 3
     - :need:`TEST_SYS_012`
     - 8 of 12 partial conditions pass; fails: blockage 0.78, blur 0.59, low light 0.59, radar misalignment 0.797
     - FAIL
   * - :need:`REQ_SYS_017` never worse than the surviving sensor
     - :need:`TEST_SYS_017`
     - fused model alone: camera lost 0.102, radar lost 0.164; monitored system 0.112 / 0.176
     - PASS (part 2)

1. Models compared
------------------

.. list-table::
   :header-rows: 1

   * - Run
     - Training
     - Clean mAP (full val / subset)
   * - B
     - Week 5 fusion: flip + class balancing, 10 epochs
     - 0.363 / 0.358
   * - C
     - B recipe + reliability gate + modality dropout (camera 10 %, radar 10 %) + random corruption
       (30 %, severity 1-5), 10 epochs from scratch
     - 0.340 / 0.327
   * - D
     - C recipe, fine-tuned 5 epochs from run B (lr 2e-4)
     - **0.375 / 0.364**

Run D has trained for 15 epochs in total (B: 10), so part of its clean gain may come from the extra
training rather than from the robustness recipe.

**Reliability gate:** a small conv net looks at both bird's-eye-view feature maps and predicts, for every
cell, a trust weight in (0, 1) for the camera and for the radar; each map is scaled before fusion. It
starts nearly open (0.88) and was meant to learn, from dropout and corruptions, when to down-weight a
sensor. **Part 2 found that it did not** (weights stay at about 0.86-0.88 even with a black camera): the
robustness comes from the training, not from the gate.

2. Results: mAP reached at severity 3 (602 frames)
--------------------------------------------------

.. list-table::
   :header-rows: 1

   * - Condition
     - Radar-only
     - Camera-only
     - Run B
     - Run C
     - **Run D**
   * - Clean
     - 0.112
     - 0.176
     - 0.358
     - 0.327
     - **0.364**
   * - TC-CAM-06 camera lost
     - 0.112
     - 0.000
     - 0.004
     - 0.101
     - **0.102**
   * - TC-RAD-02 radar lost
     - 0.000
     - 0.176
     - 0.147
     - 0.157
     - **0.164**
   * - TC-CAM-05 low light
     - 0.112
     - 0.000
     - 0.032
     - 0.206
     - **0.215**
   * - TC-CAM-03 blur
     - 0.112
     - 0.026
     - 0.104
     - **0.216**
     - 0.215
   * - TC-CAM-02 blockage
     - 0.112
     - 0.083
     - 0.222
     - 0.255
     - **0.284**
   * - TC-CAM-04 glare
     - 0.112
     - 0.136
     - 0.286
     - 0.301
     - **0.309**
   * - TC-CAM-01 water on lens
     - 0.112
     - 0.134
     - 0.297
     - 0.284
     - **0.306**
   * - TC-RAD-03 clutter
     - 0.047
     - 0.176
     - 0.243
     - 0.291
     - **0.298**
   * - TC-RAD-05 Doppler bias
     - 0.062
     - 0.176
     - 0.311
     - 0.307
     - **0.339**
   * - TC-RAD-06 misalignment
     - 0.076
     - 0.176
     - **0.294**
     - 0.271
     - 0.291
   * - **Worst case**
     - 0.000
     - 0.000
     - 0.004
     - 0.101
     - **0.102**

Single-sensor models are unaffected by corruptions of the other sensor (their clean value is shown).
Pitch error (TC-CAM-07) and radar ghosts (TC-RAD-04) cost every model less than 4 %.

.. figure:: figures/robustness_runB.png
   :width: 100%

   Run B and the single-sensor baselines: mAP retention (corrupted / clean) at severities 1, 3, 5.

.. figure:: figures/robustness_runD.png
   :width: 60%

   Run D: mAP retention at severities 1, 3, 5 (now including camera yaw error, TC-CAM-08).

3. Findings
-----------

1. **Fusion learned to depend on the camera.** Trained only on healthy data, the fused model never had
   a reason to use radar on its own. With a black image it detects almost nothing (0.004), about 30x
   worse than the radar-only model. This is the kind of hazard SOTIF analysis exists to find: adding a
   sensor made the system less robust to losing the other one.
2. **Degradation-aware training removes the collapse.** Modality dropout and corruptions raise the worst
   case 25x and make severe low light (severity 5: 0.004 to 0.12) and blur (0.014 to 0.15) usable.
3. **Training from scratch costs clean accuracy; fine-tuning does not.** Run C learned detection and
   robustness at once in 10 epochs and lost 0.03 mAP; run D started from run B and gained 0.01.
4. **A single fused model stays slightly below specialists after total loss** (91-93 % in both runs C
   and D). This motivates the monitored fallback path (ADR-0011).
5. **Camera pitch error is nearly harmless for a BEV detector; yaw is not** (0.87 at 1 deg, 0.64 at 2 deg):
   yaw moves objects sideways in the bird's-eye view. The pitch test was kept, the yaw test added.

4. Limitations and open items
-----------------------------

* Corruptions are software approximations, ordered by severity but not physically calibrated. Next
  check: compare TC-CAM-05 (low light) with real nuScenes **night** drives.
* One seed per run and 602 frames per cell: differences below about 0.01 mAP are not meaningful.
* Remaining REQ_SYS_012 failures (blockage, blur, low light, misalignment) need either stronger
  training for those conditions or monitor-triggered degraded modes; decided after part 2.
* Temporal conditions (radar-camera time offset, frozen frames) need sequences; planned for replay in
  the ROS 2 graph.
