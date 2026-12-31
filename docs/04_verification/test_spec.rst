Test Specification
==================

.. test:: Replay latency measurement
   :id: TEST_SYS_001
   :status: planned
   :verifies: REQ_SYS_001
   :level: replay

   Replay 10 nuScenes-front scenes through the full ROS 2 graph and record
   sensor-to-object-list latency; pass if p99 <= 100 ms.

.. test:: Wheel-odometry speed accuracy
   :id: TEST_SYS_004
   :status: passed (nuScenes-mini)
   :verifies: REQ_SYS_004
   :level: dataset

   Calibrate the effective wheel radius and wheel-message delay on the training scenes
   (``tools/ego/can_speed_study.py``), then compute the speed RMSE of the rear-wheel
   odometry against the localisation speed on the validation scenes while moving
   (> 1 m/s). Pass if RMSE <= 0.1 m/s. nuScenes-mini result: 0.081 m/s (scene-0916:
   0.102 m/s, borderline); to be confirmed on the full validation split.

.. test:: Doppler compensation, stationary-target residual
   :id: TEST_SYS_005
   :status: passed (nuScenes-mini)
   :verifies: REQ_SYS_005
   :level: dataset

   For every front-radar scan while moving, estimate the sensor velocity with RANSAC
   (``tools/ego/radar_comp_diagnostic.py``), compensate all detections, and compute the
   RMS radial velocity of the stationary (inlier) detections. Pass if RMS <= 0.1 m/s.
   nuScenes-mini result: 0.087 m/s (the dataset's own compensation: 0.183 m/s).

.. test:: Radar yaw-misalignment detection with injected offsets
   :id: TEST_SYS_007
   :status: partial (C++ node runs and equals Python on a real drive; injected-offset replay not yet run)
   :verifies: REQ_SYS_007
   :level: dataset, replay

   Replay every scene with at least 40 usable scans (speed > 3 m/s, yaw rate < 10 deg/s) with injected
   yaw offsets of 0, +/-0.5, +/-1, +/-2 and +/-3 deg (``tools/ego/misalignment_study.py``). Pass if every
   offset is estimated within 0.3 deg of the injected value (relative to the 0-deg baseline) within 30 s.
   nuScenes-mini result: all offsets recovered, convergence 0.1 to 8.3 s.
   Deployment status: the audit (Dec 31) found this verified offline in Python only. v1.1: the C++
   ``radar_health_node`` estimates the misalignment online from every raw radar scan (golden-tested core);
   on the scene-0061 replay it equals the Python reference on every scan and estimates -0.383 deg (111 scans).
   Open: replay with injected mounting offsets through the node (the pass criterion above).

.. test:: CAN-vs-radar consistency with injected wheel faults
   :id: TEST_SYS_008
   :status: passed (C++ chain on replay: 2 s slip reported after 1.19 s, 0.6 s slip correctly not reported, 0 false alarms)
   :verifies: REQ_SYS_008
   :level: dataset, replay

   Inject five wheel-signal conditions per scene (nominal, tyre +8%, 2 s slip of +2 m/s, 0.6 s slip,
   frozen wheels) and run the monitor against radar Doppler speed (``tools/ego/consistency_study.py``).
   Pass if no condition is flagged unless the speeds differ by more than 0.5 m/s for longer than 1 s, and
   every such condition is flagged. nuScenes-mini result: 50/50 correct, 2 s slip flagged after 1.03 to 1.13 s.
   Deployed chain (v1.1, after the Dec 31 audit found it offline only): ``radar_health_node`` (C++, independent of
   the EKF) compares rear-wheel speed with radar Doppler ego speed on every raw scan and publishes the state;
   the safety monitor turns INCONSISTENT into DEGRADED (reason ego_inconsistent), so the AEB only warns.
   Replays of scene-0061 with wheel faults injected into the CAN recording (``tools/replay/inject_faults.py``,
   ``wheel_*``), node = Python on every scan and frame: 2 s slip (+2 m/s) -> DEGRADED after 1,185 ms (limit 1.3 s:
   1 s rule + one scan + one frame), back to NOMINAL after the slip; 0.6 s slip not reported (correct); tyre +8 %
   and frozen wheels not reported, correctly by the rule: the drive is slow (4.2-4.8 m/s), so the injected error
   peaked at 0.38 m/s (tyre) and stayed above 0.5 m/s for only 0.20 s (frozen); 0 false alarms; the 7-case fault
   campaign unchanged. Clean drive: wheel-radar speed gap median 0.044, max 0.163 m/s. Limits: one slow drive, so
   the tyre and frozen faults were not exercised above the threshold; a fixed 0.5 m/s threshold cannot see an
   8 % radius error below about 6 m/s.

.. test:: Four-class detection in the forward zone
   :id: TEST_SYS_009
   :status: passed (nuScenes trainval, val split)
   :verifies: REQ_SYS_009
   :level: dataset

   Train on the official nuScenes train split and evaluate on all 6,019 validation keyframes in the
   forward zone (0-50 m, +/-32 deg) with ``tools/train/train_bev.py`` (centre-distance AP at 0.5/1/2/4 m).
   Pass if every class (car, truck/bus, pedestrian, cyclist) is detected with AP > 0 and the fused model
   is reported per class. Result (fusion run B): car 0.679, truck/bus 0.266, pedestrian 0.321, cyclist 0.184.

.. test:: Vulnerable road user recall versus single-sensor baselines
   :id: TEST_SYS_010
   :status: passed (forward zone; corridor-only evaluation pending)
   :verifies: REQ_SYS_010
   :level: dataset

   Compute pedestrian + cyclist recall at <= 0.1 false positives per frame for the radar-only,
   camera-only and fused models on the same validation keyframes (``rcf/eval/detection.py``).
   Pass if the fused model exceeds both baselines. Result: fusion 0.312, camera 0.194, radar 0.118.
   Evaluated over the whole forward zone; the requirement's narrower driving corridor is an open item.

.. test:: Robustness to partial sensor degradation
   :id: TEST_SYS_012
   :status: failed (run D: 8 of 12 partial conditions pass at severity 3)
   :verifies: REQ_SYS_012
   :level: dataset

   Run ``tools/eval/robustness_matrix.py`` on every 10th validation keyframe (602 frames) with the
   triggering-condition catalogue at severities 1, 3 and 5 (fixed seeds). Pass if mAP retention at
   severity 3 is at least 0.80 for every partial condition. Run D fails on lens blockage (0.78), blur
   (0.59), low light (0.59) and radar misalignment (0.797).

.. test:: Single-sensor fallback after total sensor loss
   :id: TEST_SYS_017
   :status: passed (mAP criteria; fallback entered 142-215 ms after the loss on fault-injected replays)
   :verifies: REQ_SYS_017
   :level: dataset, replay

   Inject total camera loss and total radar loss (TC-CAM-06, TC-RAD-02) in the robustness matrix with
   the safety monitor and fallback switch active. Pass if the fallback mAP is no lower than the
   single-sensor baseline (radar-only 0.112, camera-only 0.176 on the 602-frame subset), and if the C++
   monitor enters the fallback for a loss longer than 250 ms (ADR-0013) and publishes the degraded mode.
   Result: camera lost 0.112, radar lost 0.176, 0 % false fallbacks on clean frames
   (``--supervised``). Fault-injected replays of scene-0061 through the C++ ``safety_monitor_node``
   (``tools/replay/run_fault_campaign.sh``): black frames FALLBACK_RADAR after 142 ms, frozen image 143 ms,
   camera stream stop 215 ms, radar stream stop FALLBACK_CAMERA after 177 ms; C++ = Python on every frame.
   The trigger changed from 200 to 250 ms after a measurement of real sensor gaps (ADR-0013).
   C++ perception path (ADR-0025): radar-only and camera-only TensorRT engines equal their PyTorch models on
   full validation (0.1229, 0.1905); fusion_trt switches on the monitor's mode, and fault replays
   (``tools/replay/run_fallback_replay.sh``) produced radar-only output for black frames, frozen image and a
   camera stream stop (35 frames without an image while the camera was down), camera-only output for a radar
   stream stop, node = Python with 0 unmatched detections in every fallback frame.

.. test:: Calibrated position uncertainty coverage
   :id: TEST_SYS_011
   :status: failed (5 of 12 class/range cells below 88 % coverage)
   :verifies: REQ_SYS_011
   :level: dataset

   Run ``tools/eval/conformal_calibration.py`` on the frozen model: split validation by recording into a
   calibration and a test half, calibrate 90 % position radii per class and range bin (0-15, 15-30,
   30-50 m) on the first, and measure empirical coverage on the second. Pass if every cell reaches 88 %.
   Result (rcf_fusion_v0.2): mean coverage 89.8 %; below 88 %: truck/bus 0-15 m 71.3 % (62 calibration
   samples), pedestrian 0-15 m 87.7 %, pedestrian 15-30 m 87.7 %, cyclist 0-15 m 87.0 % (23 test samples),
   cyclist 30-50 m 87.2 %. Cause: few samples in rare cells and shift between recordings.

.. test:: Mixed-precision engine accuracy
   :id: TEST_SYS_003
   :status: passed (fp16conv engine: -0.03 mAP pt; deployed chain about -0.6 pt, estimated)
   :verifies: REQ_SYS_003
   :level: dataset

   Build the TensorRT engine from the frozen FP32 model and run ``tools/export/eval_trt_map.py --stride 1``:
   the frozen PyTorch FP32 model and the engine on all 6,019 validation keyframes, same evaluation code.
   Pass if the engine loses at most 1.0 mAP point. Result (rcf_fusion_v0.2, TensorRT 11.5, mixed FP16
   "fp16conv"): 0.3760 vs 0.3762, VRU recall unchanged. Including the deployed input pipeline (causal radar,
   dead-reckoned odometry, single antialiased resize) the loss is about 0.6 points, summed from separately
   measured parts (Week 9 report, section 7); end-to-end measurement pending the replay campaign.

.. test:: Radar propagated to the camera timestamp
   :id: TEST_SYS_006
   :status: passed
   :verifies: REQ_SYS_006
   :level: replay

   Replay scene-0061 through ego_motion_node and radar_preproc_node (``reference:=camera``) and compare
   ``/radar/front/features`` with the Python training recipe at the camera timestamp
   (``tools/replay/run_radar_features_replay.sh``). Pass if every camera image gets a cloud stamped with
   the image time, the scan selection is identical and the position error is within dead-reckoning error.
   Result: 222 clouds, 72,106 points, selection and rcs / age / dyn_prop exact, position median 3.2 cm.
   Measured benefit (``tools/eval/radar_skew.py``): referencing radar to the scan time instead costs 1.96
   mAP points.

.. test:: Tracked object list fields and C++ tracker equivalence
   :id: TEST_SYS_013
   :status: passed
   :verifies: REQ_SYS_013
   :level: replay

   Replay scene-0061 through the whole C++ chain including ``tracker_node`` (``tools/replay/run_aeb_replay.sh``)
   and compare ``/perception/tracks`` with the Python tracker run on the node's own inputs
   (``tools/replay/check_tracker.py``). Every output must carry track ID, class, position, velocity,
   covariances, existence probability and time-to-collision. Pass if IDs, classes and ages are identical in
   every frame and the values agree within float32 tolerance. Result: 223 frames, 1,359 track outputs with
   identical IDs; position 1.9e-6 m, covariances 1.5e-6 relative to the matrix scale. All 150 drives of the
   Week 10 replay campaign also passed this check.

.. test:: Degradation reported within 300 ms (fault-injected replay)
   :id: TEST_SYS_002
   :status: failed (6 of 7 fault cases within 300 ms; a 50 % lens blockage is detected after 1.4 s)
   :verifies: REQ_SYS_002
   :level: replay

   Write copies of scene-0061 with one fault switched on for 3 s (``tools/replay/inject_faults.py``:
   black frames, 50 % blockage, heavy blur, low-sun glare, camera stream stop, frozen image, radar stream
   stop), replay each through ego_motion_node, radar_preproc_node and the C++ ``safety_monitor_node``
   (``tools/replay/run_fault_campaign.sh``), and measure the time from the first faulty sample to the
   first health message with a mode other than NOMINAL. Pass if every fault is reported within 300 ms, the
   clean drive raises no alarm, and the node equals the Python reference on every frame.
   Result: black 142 ms, blur 42 ms, glare 43 ms, camera stream stop 215 ms, frozen image 143 ms, radar
   stream stop 177 ms; **50 % blockage not detected** (needs a check across frames); clean drive 0 false
   alarms; C++ = Python 7 of 7. The first campaign met 3 of 7; the fixes and the evidence behind their
   thresholds are in the Week 11 report and ADR-0013. With the temporal blockage check (ADR-0023): 50 %
   blockage detected as DEGRADED after 1,396 ms (300 ms not met: 1 s of history + 0.5 s persistence), the
   other six unchanged (42-214 ms), 0 false alarms, C++ = Python 7 of 7; clean trainval drives: 0 blockage
   alarms in 202 min of moving keyframes.

.. test:: Degraded mode limits the AEB demo to warnings
   :id: TEST_SYS_015
   :status: passed (one drive, three faults; demonstration)
   :verifies: REQ_SYS_015
   :level: replay

   Replay scene-0003 (the campaign drive with a warning and a braking) through the whole C++ chain with
   the safety monitor off and on, without a fault and with low-sun glare, heavy blur and a radar stream
   stop switched on 2 s before the first warning (``tools/replay/run_aeb_monitor_study.sh``). Pass if,
   with the monitor on, no braking stage is entered while the degraded flag is set, the monitor changes
   nothing on the clean drive, and the C++ AEB equals the Python reference given the flag it used.
   Result: clean drive 1 warning / 1 braking with the monitor off and on; with the monitor off, 2 of the 3
   faults made the AEB brake without a prior warning; with the monitor on, all three gave 1 warning and
   0 brakings; rule held and C++ = Python in 8 of 8 runs.

.. test:: Stopped lead vehicle, object-level SIL speed sweep in CARLA
   :id: TEST_SYS_018
   :status: passed (object level; one run per speed and brake variant)
   :verifies: REQ_SYS_018
   :level: simulation

   CARLA Town04, ego at 20-80 km/h (all within the FMVSS 127 tolerance of +-1.6 km/h) towards a stopped car in
   its lane, no driver braking; ground-truth objects -> tracker_node -> aeb_node -> brake model (ADR-0020:
   nominal 0.2 s / 9.5 m/s2, slow 0.3 s, weak 8.0 m/s2); ``tools/carla/run_sweep_stopped_lead.sh``. Pass if
   every run in 20-70 km/h stops at least 1.0 m short. Result with the TTC-only staging: collisions from
   50 km/h in every variant (nominal 6.2 km/h impact at 50, 35.2 km/h at 70). With TTC + required-deceleration
   staging (ADR-0021): 21 of 21 runs stopped, smallest gap 3.22 m (also at 80 km/h, outside the ODD).
   With the path-uncertainty gate (ADR-0022, default): 21 of 21 stopped, smallest gap 3.38 m in 20-70 km/h;
   at 80 km/h 1.31-2.02 m (an earlier identical run: 0.38 m with the weak brake).
   Limits: object level (perception not involved), one run per cell, simulated brake model.

.. test:: False activation, pass-through and adjacent-lane scenarios in CARLA
   :id: TEST_SYS_019
   :status: passed (object level; one run per scenario and speed)
   :verifies: REQ_SYS_019
   :level: simulation

   CARLA Town04 (curved road, radius about 140-200 m at the test site), ego at 70 and 80 km/h; pass-through:
   two parked cars at +-3.05 m lateral (4.5 m between their closest wheels); adjacent slow: a car at 30 km/h in
   the next lane. Ground-truth objects -> tracker_node -> aeb_node -> brake model (ADR-0020); the "driver" releases
   the accelerator 0.5 s after FCW; the test ends when the ego stops or passes the objects
   (``tools/carla/run_false_activation.sh``). Pass if no collision and the peak modelled deceleration stays
   below 0.25 g. Result with ADR-0021: pass-through 80 km/h full braking (FAIL). With ADR-0022: 4 of 4 PASS,
   peak 1.8 m/s2 (pre-braking, pass-through 80 km/h), adjacent-lane runs without any reaction.
   Limits: object level, one road, curved rather than the straight FMVSS track (harder), one run per cell.

.. test:: GPU memory and CPU use of the deployed stack
   :id: TEST_SYS_014
   :status: partial (GPU of fusion_trt measured; whole stack and CPU cores not measured)
   :verifies: REQ_SYS_014
   :level: simulation

   Run the deployed C++ chain (ego_motion, radar_preproc, safety_monitor, fusion_trt with the fusion and both
   fallback engines, tracker, AEB) on a replay and in the CARLA pipeline, and record the GPU memory of every process
   (nvidia-smi) and the CPU cores in use. Pass if the stack uses at most 1.5 GB of GPU memory and 4 CPU cores.
   Result so far: fusion_trt 402 MiB in the live CARLA pipeline (ADR-0019, fusion engine only); activation memory
   of the fallback engines 42 MB (radar-only) and 74 MB (camera-only, ADR-0025). Whole-stack GPU memory with all
   three engines and the CPU cores: not yet measured.

.. test:: Function unavailable outside the ODD and without inputs
   :id: TEST_SYS_016
   :status: partial (speed limit and ego-motion loss pass on injected replays; both-sensors-lost case not replayed)
   :verifies: REQ_SYS_016
   :level: replay, simulation

   Replay drives with injected faults and drive the CARLA ego above the ODD: ego speed above 70 km/h, ego-motion
   input stopped for more than 200 ms, camera and radar both stopped for more than 250 ms. Pass if the monitor
   reports UNAVAILABLE in each case within the stated time and fusion_trt publishes no objects.
   Result (Week 13): the monitor's ``OddCheck`` (70 km/h, released 2 km/h below) and an ``/ego/twist`` watchdog
   (0.2 s) put the state machine in UNAVAILABLE at once, in Python and C++. Replays of scene-0061 with a scripted
   ego twist instead of ego_motion_node (``tools/replay/fake_twist.py``, ``EGO_FAKE=overspeed|loss``):
   80 km/h for 3 s -> UNAVAILABLE after 28 ms, back to NOMINAL 329 ms after; ego twist stopped for 3 s ->
   UNAVAILABLE after 201 ms (watchdog), back 532 ms after; C++ = Python on every step, 0 false alarms; the 7-case
   fault campaign unchanged. Open: the both-sensors-lost case (no combined fault in the injector yet) and a real
   drive above 70 km/h. The earlier CARLA runs at 80 km/h (ADR-0021, ADR-0022) ran without this check.
