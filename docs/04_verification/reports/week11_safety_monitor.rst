Verification report: C++ safety monitor, fault injection and the degraded-mode AEB (Week 11)
============================================================================================

:Question: does the C++ safety monitor reproduce its Python reference on real replayed data, does it report
           sensor faults within 300 ms without raising alarms on a healthy drive, and does its degraded flag
           really stop the demonstration AEB from braking on untrusted perception?
:Code: ``perception/rcf/monitor`` (Python reference: per-frame checks, ``FrameChange``, state machine),
       ``ros2_ws/src/rcf_safety_monitor`` (C++ core, ``safety_monitor_node``), ``rcf_msgs/SensorHealth``,
       ``tools/replay`` (``check_monitor.py``, ``inject_faults.py``, ``run_fault_campaign.sh``,
       ``fault_campaign_summary.py``, ``run_aeb_monitor_study.sh``, ``aeb_monitor_study.py``),
       ``tools/eval/stream_timing_study.py``, ``tools/release/export_monitor_params.py``
:Platform: i7-13620H, RTX 4060 Laptop GPU (fusion only), ROS 2 Humble in the dev container, real-time replay.
:Requirements: REQ_SYS_002 (TEST_SYS_002 **failed**, 6 of 7 faults), REQ_SYS_015 (TEST_SYS_015 passed),
               REQ_SYS_017 (TEST_SYS_017 latency part now measured; trigger changed by ADR-0013)
:Numbers: filled from the result files by ``tools/release/fill_week11_report.py``; the data are in
          ``reports/data/*_week11.json``.

Summary
-------

.. list-table::
   :header-rows: 1

   * - Check
     - Data
     - Result
   * - C++ monitor node vs Python, healthy drive
     - scene-0061, 224 frames at 12 Hz
     - every frame identical (camera metrics within 1.4e-13, flags, frame change, modes);
       **0 false alarms** after start-up; 22.0 ms median per frame
   * - Fault detection within 300 ms (:need:`REQ_SYS_002`)
     - 7 faults injected into scene-0061, 3 s each
     - first campaign **3 of 7**; after the fixes **6 of 7**: black 142 ms,
       blur 42 ms, glare 43 ms, camera stream stop 215 ms, frozen image
       143 ms, radar stream stop 177 ms; **50 % blockage not detected**
   * - Thresholds for the new checks
     - nuScenes trainval metadata (197,465 camera and 221,861 radar gaps), nuScenes-mini sweeps
     - longest normal gap 300 ms camera, 231 ms radar; smallest real frame-to-frame
       change 0.61 grey levels -> timeouts 250 ms, frozen below 0.2 (ADR-0013)
   * - Degraded mode limits the AEB (:need:`REQ_SYS_015`)
     - scene-0003 (the campaign drive with a warning and a braking), 3 faults, monitor off / on
     - monitor off: 2 of 3 faults made the AEB **brake without a prior warning**; monitor on:
       **0 brakings** in all 3, warnings kept; healthy drive unchanged; C++ = Python 8/8
   * - Processing time
     - every frame of the replays
     - 22.0 ms median, 26.7 ms p99: within the frame period, but **over the
       planned 3 ms budget** (full-resolution JPEG decode and resize, done a second time beside the fusion node)

1. The monitor as a ROS 2 node
------------------------------

``safety_monitor_node`` reads the raw camera stream (not the perception output, so a perception fault cannot
hide a sensor fault), decodes and resizes each image exactly as ``fusion_trt`` does (libjpeg-turbo,
Pillow-exact antialiased resize to 800 x 448: the image the thresholds were calibrated on), pairs it with
the radar features of the same timestamp and runs the explicit checks of the Week 6 monitor. It publishes
``/safety/health`` (``rcf_msgs/SensorHealth``: active and single-frame mode, reasons, all metrics),
``/safety/degraded`` for the AEB and ``/diagnostics``. Thresholds come from a parameter file generated from
the calibration, with the SHA-256 of its source (``tools/release/export_monitor_params.py``).

**Equivalence.** ``check_monitor.py`` records every health message during a real-time replay and redoes
each frame in Python from the JPEG in the recording, decoded with Pillow. It feeds the Python state machine
the same frames and watchdog steps in the order the node processed them. So the comparison covers the C++
decode, resize, checks, frame change and state machine together.

.. figure:: figures/monitor_clean_week11.png
   :width: 100%

   Healthy drive scene-0061: camera health against the calibrated thresholds and the active mode. The short
   purple start is the start-up (no radar features yet: camera-only until 5 healthy frames), reported
   separately from false alarms. The saturated share peaks close to its limit (about 12 % margin): a
   sunnier drive could raise a false DEGRADED flag.

Result: 224 frames, all identical; largest metric difference 1.4e-13 (relative);
0 false alarms after the first second; 5 start-up frames in fallback.

2. Fault injection: first campaign
----------------------------------

``inject_faults.py`` writes a copy of the recording with one fault switched on from 8 s to 11 s: camera
faults from the robustness corruption library (applied to the full-resolution image and re-encoded),
stream faults by dropping messages. Every other message is copied byte for byte. A sidecar file records
the first and last affected sample, and latency is measured from the first faulty sample to the first
health message with a mode other than NOMINAL, on the replay clock.

The predictions were written down before the first run. They and the results:

.. list-table::
   :header-rows: 1

   * - Fault
     - Predicted
     - First campaign
     - Cause
   * - Black frames
     - detected, ~110 ms
     - 144 ms
     - (as designed: 2 frames)
   * - Heavy blur
     - detected, ~25 ms
     - 43 ms
     - (as designed)
   * - Low-sun glare
     - detected, ~25 ms
     - 43 ms
     - (as designed)
   * - 50 % blockage
     - may be missed
     - not detected
     - half the image is still normal; no single-frame check fires
   * - Camera stream stops
     - too slow, wrong mode
     - 563 ms, UNAVAILABLE
     - the watchdog was debounced like a frame check (2 timeouts) and also declared the radar lost
   * - Frozen image
     - not detected
     - not detected
     - every check looks at one frame alone; an old perfect image looks healthy
   * - Radar stream stops
     - too slow
     - 548 ms
     - the monitor counted radar points, which the radar node keeps for 0.5 s after the last scan

Measured latencies were 20-35 ms above the estimates: transport and the 22 ms of processing per frame were
not in them. The first campaign's results were not archived; the tools at commit ``4164eda`` reproduce it.

3. Data before thresholds
-------------------------

Each fix needs a threshold, and a guessed one either fires on normal driving or reacts late. So the normal
behaviour was measured first (``tools/eval/stream_timing_study.py``):

.. list-table::
   :header-rows: 1

   * - Quantity
     - Samples
     - Median
     - 99.9 %
     - Extreme
     - Above 200 ms
     - Above 250 ms
   * - Camera gap (CAM_FRONT)
     - 197,465
     - 100 ms
     - 200 ms
     - max 300 ms
     - 41
     - 2
   * - Radar gap (RADAR_FRONT)
     - 221,861
     - 75 ms
     - 151 ms
     - max 231 ms
     - 4
     - 0
   * - Frame-to-frame change (grey levels)
     - 2,332 pairs, 10 drives
     - 7.28
     - 0.1 %: 0.62
     - min 0.61
     - -
     - -

.. figure:: figures/stream_timing_week11.png
   :width: 100%

   Left and middle: time between consecutive frames on all nuScenes trainval drives (log scale). The camera
   recording drops single frames, so gaps of 150-250 ms are normal. Right: change of the monitor's block grid
   between consecutive real frames; a frozen image gives exactly 0.

Decisions (ADR-0013 for the timeouts):

* **Stream timeouts 250 ms** (about three nominal periods) for camera and radar. Only 2 of 197,465
  camera gaps and no radar gap exceed it. A timeout enters the fallback at once: the timeout itself is
  the persistence check. The camera watchdog keeps the radar's own state.
* **Radar stream watchdog on the raw scans**, not on the accumulated points.
* **Frozen image**: mean absolute change of the block grid below 0.2 grey levels, from exact integer sums
  (bit-identical in C++ and Python), counts as a lost camera frame with the usual 2-frame debounce. The
  smallest real change was 0.61 (standstill included), but only on 10 drives.
* REQ_SYS_017 and the sensor part of REQ_SYS_016 change from 200 to 250 ms: at 200 ms the recordings would
  have triggered about 9 fallbacks per hour without any fault. The change is based on the recording
  timestamps, not on the campaign's latencies, and is recorded as a requirement change, not a test
  re-interpretation.

4. Fault injection after the fixes
----------------------------------

The same seven fault recordings, rerun (the fault copies were not regenerated):

.. list-table::
   :header-rows: 1

   * - Fault
     - Detected as
     - Latency
     - 300 ms
     - Back to NOMINAL after the fault
     - False alarms before the fault
     - C++ = Python
   * - Black frames
     - FALLBACK_RADAR
     - 142 ms
     - met
     - 442 ms
     - 0
     - yes
   * - 50 % blockage
     - not detected
     - -
     - **not detected**
     - -
     - 0
     - yes
   * - Heavy blur
     - DEGRADED
     - 42 ms
     - met
     - 98 ms
     - 0
     - yes
   * - Low-sun glare
     - DEGRADED
     - 43 ms
     - met
     - 98 ms
     - 0
     - yes
   * - Camera stream stops
     - FALLBACK_RADAR
     - 215 ms
     - met
     - 444 ms
     - 0
     - yes
   * - Frozen image
     - FALLBACK_RADAR
     - 143 ms
     - met
     - 444 ms
     - 0
     - yes
   * - Radar stream stops
     - FALLBACK_CAMERA
     - 177 ms
     - met
     - 593 ms
     - 0
     - yes

.. figure:: figures/fault_campaign_week11.png
   :width: 100%

   Active mode per fault case. Black strip: fault on; dashed line: the 300 ms deadline; red line: detected.

.. figure:: figures/fault_camera_stream_stop_week11.png
   :width: 100%

   Detail: camera stream stops. No frames arrive, so the metric panels are empty during the fault; the
   watchdog switches to the radar-only path after the timeout and recovers 5 healthy frames after the camera
   returns.

The predictions for the rerun were 170-230 ms (camera stream), 110-220 ms (frozen) and 180-210 ms (radar
stream); all three landed inside or just below these ranges. Black frames are now caught by two independent
checks (no contrast, and no change between frames).

5. Degraded mode and the AEB demo
---------------------------------

**Design.** Scene-0003 is the drive of the Week 10 campaign with a warning and a braking. Each fault starts
2 s before the first warning (14.5-19.5 s after the first message) and the same recording is replayed through the whole C++ chain
(ego motion, radar, TensorRT fusion, tracker, AEB) twice: monitor off and monitor on. Within a pair the
perception inputs are identical, so a difference comes from the monitor alone. Rule checked in every run:
no braking stage is entered while the degraded flag is set (braking already in progress may continue).

.. list-table::
   :header-rows: 1

   * - Case
     - Monitor
     - Warnings
     - Brakings
     - Frames degraded
     - Brakings entered while degraded
     - C++ = Python
   * - No fault
     - off
     - 1
     - 1
     - 0/39
     - 0
     - yes
   * - No fault
     - on
     - 1
     - 1
     - 0/39
     - 0
     - yes
   * - Low-sun glare
     - off
     - 0
     - 1
     - 0/39
     - 0
     - yes
   * - Low-sun glare
     - on
     - 1
     - 0
     - 10/39
     - 0
     - yes
   * - Heavy blur
     - off
     - 1
     - 1
     - 0/39
     - 0
     - yes
   * - Heavy blur
     - on
     - 1
     - 0
     - 10/39
     - 0
     - yes
   * - Radar stream stops
     - off
     - 0
     - 1
     - 0/39
     - 0
     - yes
   * - Radar stream stops
     - on
     - 1
     - 0
     - 10/39
     - 0
     - yes

.. figure:: figures/aeb_monitor_week11.png
   :width: 100%

   AEB state per run (top of each row), the monitor's degraded flag (thin purple strip) and the fault window
   (black strip).

Findings:

* With the monitor off, two of the faults (glare, radar stream stop) made the AEB go **straight to braking
  without a warning first**: degraded inputs made it more aggressive, not more careful. This is the hazard
  REQ_SYS_015 addresses.
* With the monitor on, every fault case gives a warning and no braking, and the healthy drive is unchanged.
* What this does not show: it is one drive at 2 Hz, so it demonstrates the mechanism, not a rate. The braking
  in this drive was itself a nuisance activation (Week 10), so limiting it happened to be right here. The
  trade-off is deliberate: while a sensor is degraded, a real hazard gets a warning, not automatic braking.
* The healthy run showed no start-up degradation, although some had been predicted; the reason was not
  investigated, and it does not affect the fault results.

6. Lessons
----------

* **Predict, then measure.** Every prediction of the first campaign held, including the failures. That is
  what made the fixes quick: the causes were already understood.
* **Debouncing a timeout doubles it.** A stream timeout already is a persistence check.
* **Measure what is normal before choosing a threshold.** The recordings drop camera frames; a 200 ms
  trigger, the value in the requirement, would have fired about 9 times per hour.
* **Test the monitor with the consumer.** Without supervision, degraded inputs made the AEB brake without
  warning; that only showed when the whole chain ran with injected faults.
* **Environment pitfall:** sourcing ROS before ``pytest`` loads old ROS test plugins that break the run; the
  scripts run the Python tests without the ROS paths.

7. Limitations and open items
-----------------------------

* **Partial blockage is not detected** (TEST_SYS_002 failed). Planned: a check across frames (tiles that
  stop changing while the car moves).
* The frozen-image threshold comes from 10 drives only; re-check on more full-rate drives.
* Processing time 22-24 ms per frame, against a 3 ms budget: the full-resolution decode and resize run twice
  (monitor and fusion). Options: share the decoded image, or decode at half resolution and recalibrate.
* The AEB study is one drive; the camera of the campaign recordings runs at 2 Hz (camera timeout raised to
  0.9 s for them).
* Night false alarms of the camera checks (Week 6: 8.3 %) and the narrow saturated-share margin are not
  re-measured here.
* The ego-motion timeout of REQ_SYS_016 is not implemented yet.
