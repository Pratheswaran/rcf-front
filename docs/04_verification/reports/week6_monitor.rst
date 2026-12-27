Verification report: health monitor and single-sensor fallback (Week 6, part 2)
===============================================================================

:Question: does the monitored system (health monitor + fallback, ADR-0011) meet "never worse than the
           surviving sensor", and how well does the monitor detect degraded inputs?
:Code: ``perception/rcf/monitor`` (checks, mode selection, debounce state machine, calibrated
       ``thresholds.json``), ``tools/eval/robustness_matrix.py --supervised``,
       ``tools/eval/calibrate_monitor.py``
:Models: radar-only, camera-only and fusion run D (``checkpoints/fusion_robust_ft``)

Summary
-------

.. list-table::
   :header-rows: 1

   * - Requirement / KPI
     - Result
     - Verdict
   * - :need:`REQ_SYS_017` camera lost
     - monitored system 0.112 = radar-only 0.112 (fused model alone: 0.102)
     - PASS
   * - :need:`REQ_SYS_017` radar lost
     - monitored system 0.176 = camera-only 0.176 (fused model alone: 0.164)
     - PASS
   * - False fallbacks on clean frames
     - 0.0 % (602 frames)
     - PASS
   * - Degraded-flag false alarms on clean frames
     - 1.8 % (day 1.1 %, night 8.3 %) after calibration; 14.6 % before
     - acceptable, night open
   * - Monitor KPI: AUROC >= 0.9 at severity 3
     - blur 1.00, glare 0.96, low light 0.88, blockage 0.58, water 0.51
     - 2 of 5
   * - 200 ms detection (:need:`REQ_SYS_017`)
     - debounce logic unit-tested (2 frames at 10 Hz); not measurable on 2 Hz keyframes
     - pending replay (Week 11)

1. Monitor design
-----------------

Explicit checks on the raw inputs, no neural network, so their behaviour is explainable and testable:

.. list-table::
   :header-rows: 1

   * - Sensor
     - Signal
     - Decision
   * - Camera
     - grey-level contrast of the whole frame
     - below 4: camera lost (black, white or uniform frame)
   * - Camera
     - share of textureless tiles, dark pixels, saturated pixels; sharpness (Laplacian variance on a
       4 x 4 block-averaged image)
     - any above its calibrated threshold: degraded flag
   * - Radar
     - number of detections in the accumulated scan
     - zero: radar lost

Modes: NOMINAL and DEGRADED use the fused model (it beats both single sensors under partial
degradation); camera lost selects the radar-only model, radar lost the camera-only model; both lost:
UNAVAILABLE. A state machine enters a fallback after 2 consecutive lost frames (200 ms at 10 Hz), so a
single dropped message does not switch, and returns after 5 healthy frames (hysteresis).

2. Monitored system in the robustness matrix
--------------------------------------------

Same 602 validation frames and seeded corruptions as part 1; per frame, the monitor picks the model.

.. list-table::
   :header-rows: 1

   * - Condition
     - Fused model alone (run D)
     - Monitored system
     - Single-sensor reference
   * - Clean
     - 0.364
     - 0.364
     - -
   * - Camera lost (TC-CAM-06)
     - 0.102
     - **0.112**
     - radar-only 0.112
   * - Radar lost (TC-RAD-02)
     - 0.164
     - **0.176**
     - camera-only 0.176

Every partial condition gives the same result as run D, because those frames stay on the fused model.

3. Calibration of the degraded flag
-----------------------------------

The first thresholds were set from a handful of frames and flagged 15 % of clean frames. They were
recalibrated on 1,204 clean validation frames (120 at night): each threshold at the 99.5 % quantile of
clean frames, so all four checks together flag 1.8 %. The thresholds are versioned in
``perception/rcf/monitor/thresholds.json`` and loaded automatically.

.. list-table::
   :header-rows: 1

   * - Condition
     - Detected at sev 1 / 3 / 5
     - AUROC at sev 3
   * - Blur
     - 6 % / 97 % / 100 %
     - 1.00
   * - Glare
     - 3 % / 68 % / 100 %
     - 0.96
   * - Low light
     - 28 % / 19 % / 9 %
     - 0.88
   * - Blockage
     - 2 % / 2 % / 6 %
     - 0.58
   * - Water on lens
     - 2 % / 2 % / 9 %
     - 0.51

.. figure:: figures/monitor_calibration.png
   :width: 100%

   Degradation score on clean frames and at severity 3 per condition (> 1 = flagged).

**Findings**

1. **Blur and glare are easy** to detect from one frame (sharpness collapses, pixels saturate).
2. **Low light gets harder to detect as it gets darker**: sensor noise looks like fine detail to the
   sharpness check, and the dark-pixel threshold must sit high because normal night frames are dark.
3. **Blockage and water drops are invisible to whole-frame checks**: a mud patch looks like night sky, a
   grey wall or the side of a truck. Production systems detect them **over time**: regions that do not
   change while the vehicle moves are blocked. That needs the full 12 Hz camera stream (planned for
   the ROS 2 replay, Week 11).

4. The reliability gate is inactive
-----------------------------------

The average gate weight of run D stays at 0.86 (camera) and 0.88 (radar) in every condition, even with
a black camera image. The gate did not learn to down-weight a failed sensor; run D's robustness comes
from degradation-aware training (modality dropout and corruptions), not from the gate. Consequences:
the gate is not used as a health signal (explicit checks instead), and an ablation without the gate is
an optional open item.

5. Residual risks and open items
--------------------------------

* **Undetected partial degradation:** lens water and blockage at severity 3 are not flagged; run D still
  keeps 84 % and 78 % of its mAP there. Mitigation: temporal blockage detection in the replay (Week 11).
* **Night:** 8.3 % false degraded flags at night; candidate fix: day/night threshold sets.
* **Radar partial degradation** is not checked by this monitor. Doppler bias and misalignment are what
  the Week 3 stationary-residual consistency monitor and misalignment estimator detect; to be connected
  in the ROS 2 safety monitor.
* Detection latency (200 ms) and frozen-frame detection need sequences: verified in the replay.
* Corruptions are synthetic; thresholds were calibrated on real clean frames, but detection rates
  hold only for the modelled effects.
