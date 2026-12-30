Verification report: tracker, AEB demo and a false-activation replay campaign (Week 10)
=======================================================================================

:Question: does the C++ tracker reproduce its Python reference, what does tracking add to the detections,
           and how often would a demonstration AEB fed by the whole C++ chain warn or brake on real drives
           in which nothing happened?
:Code: ``perception/rcf/track`` (Python tracker), ``ros2_ws/src/rcf_tracker`` (C++ core, ``frames``,
       ``tracker_node``), ``perception/rcf/aeb`` (Python AEB reference), ``ros2_ws/src/rcf_aeb_demo``
       (C++ core, ``aeb_node``), ``rcf_msgs`` (``TrackedObjectArray``, ``AebCommand``), ``tools/track``
       (evaluation), ``tools/replay`` (replay checks, ``run_campaign.sh``, ``campaign_summary.py``,
       ``plot_replay.py``), ``tools/data/scene_to_mcap.py`` (split-wide export)
:Platform: RTX 4060 Laptop GPU, i7-13620H, ROS 2 Humble in the dev container, real-time replay of recordings.
:Requirements: REQ_SYS_013 (tracked object fields; TEST_SYS_013 passed), REQ_SYS_015 (degraded mode =
               warnings only: AEB side unit-tested, safety monitor pending)
:Important: the AEB is a **demonstration consumer** of the perception output, not a production AEB: demo
            thresholds, no driver-override logic, no brake model.

Summary
-------

.. list-table::
   :header-rows: 1

   * - Check
     - Data
     - Result
   * - Tracker vs detections (held out)
     - validation half B, 3,087 keyframes (2 Hz)
     - false positives **-45 %** (1,530 vs 2,762); MOTA 0.367 vs MODA 0.363; 283 ID switches;
       velocity and position error higher than single detections (see section 1)
   * - C++ tracker vs Python (golden files)
     - synthetic sequence (CI) + 20 real validation scenes (local)
     - 5,027 track states, worst difference **2.4e-12**, after fixing a real numerical defect (section 2)
   * - ``tracker_node`` on whole-chain replay vs Python on the node's inputs
     - scene-0061, 223 frames
     - 1,359 track outputs, IDs identical; position 1.9e-6 m; tracker step 0.11-0.12 ms median,
       0.7-1.0 ms p99 (budget 5 ms)
   * - ``aeb_node`` vs Python reference
     - 7 scenario tests in both languages; every replay frame
     - identical closed-loop trace in the tests; identical decisions on every frame of every replay
   * - **False-activation campaign** (whole C++ chain: camera + radar -> fusion -> tracker -> AEB)
     - **all 150 nuScenes validation drives** (held out from training), 49 min of driving,
       35 min above 10 km/h, camera 2 Hz
     - campaign node: **3 warnings, 2 brakings** (3.4 per hour); every
       activation inspected: all nuisance, from 2 causes; after the adopted change (ignore oncoming objects):
       **1 warning, 1 braking** (1.7 per hour, exploratory)

1. What the tracker adds
------------------------

**Design.** Unscented Kalman filter (constant turn rate and velocity for vehicles and cyclists, constant
velocity for pedestrians), Hungarian assignment on Mahalanobis distance (gate chi-square 99 %), 2-of-3
confirmation, log-odds existence probability, time-to-collision. Inputs are the deployed model's detections
on the causal-radar validation cache with CAN odometry; ground-truth identities from nuScenes instance tokens.

**Protocol.** Validation scenes split into fixed halves by a hash of the scene name. All choices were made on
half A; half B was evaluated once per configuration.

Choices made on half A, each from a measured diagnostic:

* **No coasting** (tracks are output only in frames with a detection): at 2 Hz a coasted prediction is
  0.5 s old and costs false positives.
* **Confirmation delay kept**: removing it raised false positives by 75 % and doubled ID switches.
* **Ego motion is not a factor**: map poses and dead-reckoned poses differ by about 1 cm here.
* **Measurement noise = calibrated 90 % radii** (Week 7), not a noise fit: radii used as Kalman noise pull
  tracks off good detections (95th percentile 1.35 m); a robust noise fit on train fixes that (0.51 m) but
  triples ID switches, because one noise level cannot fit parked and moving cars at once.

Held-out half B (3,087 keyframes), with the final tracker (section 2):

.. list-table::
   :header-rows: 1

   * - Metric
     - Detections
     - Tracks
   * - False positives
     - 2,762
     - **1,530 (-45 %)**
   * - False negatives
     - 4,598
     - 5,495 (+19 %, confirmation delay)
   * - MODA / MOTA
     - 0.363
     - 0.367
   * - ID switches
     - -
     - 283
   * - Velocity error, median
     - 0.228 m/s
     - 0.256 m/s
   * - Position error, median
     - 0.297 m
     - 0.384 m

At 2 Hz the tracker's value is **false-positive suppression, identities and time-to-collision**, not
accuracy: a filter cannot beat single detections whose noise it does not know well. Data:
``data/tracking_B_final.json``.

2. C++ tracker and a real numerical defect
------------------------------------------

The C++ core (Eigen, no ROS, ``-Werror``) is checked against golden files from the Python tracker
(ADR-0007): a synthetic sequence in CI and 20 real validation scenes locally (nuScenes-derived files are
not committed).

On 3 scenes everything matched to 1e-12. **On 20 scenes one track of 5,013 diverged** (scene-0095, track 30,
state difference up to 3.7). Investigation:

1. Hypothesis "covariance repair decided differently by numpy and Eigen": made deterministic in both
   (eigenvalue test instead of a failed Cholesky) - **no change**, and 4 of the 5 tracks that needed repairs
   matched anyway. Hypothesis rejected.
2. Hypothesis "heading wrap": track 30's heading sigma points spread over **170-600 degrees** before the
   divergence (its heading was unobservable). Sigma points near +-180 degrees are wrapped discontinuously,
   so a last-bit rounding difference flips a point from +pi to -pi. **Confirmed**: capping the heading
   sigma-point spread at 90 degrees (in both languages) gives 5,027 states with worst difference 2.4e-12.

The cap changes behaviour slightly, so half B was re-measured (the numbers in section 1): MOTA 0.369 -> 0.367,
ID switches 270 -> 283, velocity error 0.278 -> 0.256 m/s. An earlier commit message had claimed "1e-12"
from 3 scenes; the correction is recorded in the fixing commit, and commits now run only if tests pass.

3. ``tracker_node`` on the whole C++ chain
------------------------------------------

``tracker_node`` subscribes to ``/perception/objects`` and ``/ego/twist``, tracks in the frame of a
dead-reckoned ego pose (as the radar node) and publishes ``/perception/tracks`` (REQ_SYS_013 fields:
ID, class, position, velocity, covariances, existence, time-to-collision including the ego yaw-rate term).
It also publishes the pose and twist it used, so the replay check can rerun the Python tracker on exactly
the node's inputs.

Replay of scene-0061 through ego_motion -> radar_preproc -> fusion_trt -> tracker: 223 frames,
1,359 track outputs, **IDs, classes, ages identical**; position 1.9e-6 m, velocity 1.1e-6 m/s, covariances
1.5e-6 relative to the matrix scale. Tracker step 108-123 us median, 0.72-0.96 ms p99 over two runs.

*Lesson:* the first run "failed" on covariances with an entry-wise relative error of 8e-4. The off-diagonal
entries are rounding noise around zero, so entry-wise relative error is ill-defined; compared to the matrix
scale the error is 9e-7 (absolute 9.5e-8 m^2). The checker now reports both numbers.

4. AEB demonstration consumer
-----------------------------

Python reference ``rcf.aeb`` and C++ port ``rcf_aeb_demo`` with the same arithmetic. Per frame:

* **Path:** circular arc with curvature yaw rate / speed; an object is in path if its lateral offset from
  the arc is within +-1 m plus half its width.
* **Urgency:** time-to-collision along the path; required deceleration to avoid it.
* **Stages:** warning (FCW) below 2.6 s, partial braking 4 m/s^2 below 1.6 s, full braking 9 m/s^2 below
  1.0 s; a stage is entered after 0.15 s of request (filters one-frame ghosts), left after 0.3 s above
  threshold + 0.3 s hysteresis; full braking latched until stop or no target; off below 10 km/h.
* **Degraded mode** (input from the Week 11 safety monitor): new escalations capped at FCW (REQ_SYS_015).
* **Oncoming objects ignored** (added after the campaign, section 6).

Scenario tests in both languages: 50 km/h towards a stopped car (warning at 33 m, partial braking at 20 m,
full at 8.6 m, stop 3.4 m short; state-change times identical in Python and C++), degraded mode (warns,
never brakes), parked car ahead while in a curve (ignored by the arc model), one-frame ghost, low speed,
low existence, release, oncoming car.

5. False-activation replay campaign
-----------------------------------

**Setup.** All 150 validation drives exported to recordings and replayed in real time through the
whole C++ chain, each with the tracker and AEB checks and a figure. The drives contain no collision, so
an AEB braking is at least unnecessary in hindsight. Because C++ equals Python on every frame
(150 / 150 drives passed both checks), alternative AEB configurations were re-run offline on the recorded
tracks in seconds.

**Data limitation.** For trainval only camera keyframes were downloaded (2 Hz); radar and CAN are full rate.
At 2 Hz the 0.15 s confirmation effectively needs two frames (0.5 s), which probably under-counts brief
activations compared with 12 Hz, and the time-to-collision can pass two stage thresholds between frames
(observed: warning followed directly by full braking).

.. list-table:: Activations on 35 min of driving above 10 km/h (same drives for every row)
   :header-rows: 1

   * - Configuration
     - Warnings (FCW)
     - per hour
     - Brakings
     - per hour
   * - curved (campaign node)
     - 3
     - 5.1
     - 2
     - 3.4
   * - straight path
     - 9
     - 15.4
     - 6
     - 10.3
   * - no confirmation timer
     - 16
     - 27.4
     - 6
     - 10.3
   * - lateral prediction (offline)
     - 5
     - 8.6
     - 3
     - 5.1
   * - **curved + ignore oncoming (new default)**
     - 1
     - 1.7
     - 1
     - 1.7

.. figure:: figures/campaign_week10_summary.png
   :width: 100%

   Activations per hour for each configuration. Campaign node = recorded from the C++ chain; the other rows
   are offline re-runs of the Python reference on the same tracks.

**Statistical caution.** 2 brakings in 0.58 hours give a 95 % interval of roughly
0.4-12.4 per hour; 1 braking gives 0.0-9.5 per hour. The **comparisons** between rows are
stronger than any absolute rate, because every row runs on exactly the same drives and tracks.

6. Every activation inspected
-----------------------------

Each figure shows four camera frames with the tracked objects the AEB received (red = AEB target), a
bird's-eye view with the predicted path corridor, and the timeline. Camera images: nuScenes (Motional),
CC BY-NC-SA 4.0.

**Pedestrian position error (scene-0003, Singapore).** After a car-park barrier, at 13 km/h towards a
crosswalk: warning, then full braking on a pedestrian-sized target about 10 m ahead, while the visible
pedestrians walk just beside the box. The model's 90 % pedestrian position radius at 0-15 m is 2.3 m, wider
than the path corridor. A candidate fix, judging the lateral position at arrival, made results worse
(5 warnings / 3 brakings) and did not remove this event: **rejected**. This cause is open.

.. figure:: figures/case_scene-0003.jpg
   :width: 100%

   scene-0003: braking for a pedestrian-sized target at a crosswalk (campaign node).

**Curved path reaching oncoming traffic (scene-1062, scene-0106).** At night on a wet road near a STOP sign,
with the driver already braking, the right-curving predicted path swept into an oncoming car: full braking
with no warning first (2 Hz stage skip). In scene-0106 (Boston) the left-curving path reached an oncoming
car 30 m ahead: warning.

.. figure:: figures/case_scene-1062.jpg
   :width: 100%

   scene-1062: full braking for an oncoming car reached by the extrapolated curve (campaign node, before
   the change).

**Straight corridor in turns (why the arc model).** The straight-corridor variant braked in 6 drives; for
example in scene-0221 (turning left) it targets a car waiting straight ahead, with full braking at
time-to-collision 0.1 s. The arc follows the real turn.

.. figure:: figures/case_scene-0221_straight.jpg
   :width: 100%

   scene-0221, offline variant "straight": the straight corridor brakes for a car the vehicle is turning away from.

7. Decisions
------------

.. list-table::
   :header-rows: 1

   * - Decision
     - Evidence
   * - Keep the curved path model
     - same drives: 2 brakings vs 6 for the straight corridor; figures show the
       straight corridor braking in turns
   * - Keep the confirmation timer
     - without it: 16 warnings instead of 3
   * - Do not adopt lateral prediction
     - more activations (5 / 3), the pedestrian case unchanged
   * - **Ignore oncoming objects (> 2 m/s towards the ego), default on in C++ and Python**
     - removes 2 of 3 nuisance activations (offline: 1 / 1); whole-chain re-run:
       scene-0106 and scene-1062 quiet, scene-0003 unchanged, checks pass. Scope argument independent of
       these drives: FMVSS 127 tests lead-vehicle and pedestrian scenarios, not head-on, which production
       systems treat as a separate function. **Trade-off: no reaction to head-on threats**; the rule uses
       velocity, not class

8. Lessons
----------

* **A pass on 3 scenes is not a pass**: the heading-wrap defect appeared in 1 track of 5,000 on 20 scenes.
* **Test the test metric**: entry-wise relative error on covariance matrices reported a failure that did not exist.
* **Look at the scene**: two of the three activations had a cause (oncoming traffic) that no aggregate
  number pointed to; camera views with the AEB's target turned guesses into findings.
* **Figures can mislead too**: the first timeline marked a minimum inside a stretch where the AEB was off,
  and a silently skipped camera row (float timestamps losing 30 ns) hid the scene; both were found by
  reading the figures, and fixed.
* **Keep rejected ideas**: lateral prediction looked plausible and made things worse.

9. Limitations and open items
-----------------------------

* Exploratory rates: the adopted change was chosen after inspecting these drives, so the post-change rate
  is optimistic. Confirmation needs other data (CARLA scenarios in Week 12, or fresh drives).
* 2 Hz camera in the campaign; short drives (about 20 s each); 35 min above 10 km/h in total.
* "No collision" means no recorded crash, not that every activation was wrong; each was judged from the
  figures by eye.
* The AEB has no notion of driver intent and no brake model; production false-positive targets are far lower.
* Open: pedestrian position error vs corridor width (better localisation or an uncertainty-aware in-path
  test); tracker tuned at 2 Hz but deployed at 12 Hz (needs interpolated ground truth); heading measurement
  from the detector's box yaw; Doppler measurement update; head-on and turn-across-path out of scope.
