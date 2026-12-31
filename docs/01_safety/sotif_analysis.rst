SOTIF analysis (simplified)
===========================

:Purpose: list the scenarios in which the function can behave hazardously *without any component failing*
          (ISO 21448, safety of the intended functionality), with the evidence for each, what was done about it
          and the risk that remains; and state how far the project's validation evidence goes
:Status: draft, Week 13. Built from results already in the verification reports; no new experiments.
         Illustrative in the same way as the :doc:`hara`.
:Related: :doc:`hara` (hazardous events HE-01 to HE-05, safety goals), :doc:`sotif_triggering_conditions`
          (the corruption models used to test the triggering conditions)

.. note::
   The HARA covers what happens when the function malfunctions. SOTIF covers what happens when everything works
   as designed but the design is not good enough for the situation: a path prediction that is wrong in a curve, a
   detector that places a pedestrian 2 m off, a monitor that needs 1.4 s to notice a blocked lens. ISO 21448 sorts
   scenarios into four areas: known safe (1), **known unsafe (2)**, **unknown unsafe (3)** and unknown safe (4).
   The work is to move scenarios out of areas 2 and 3, and to argue that what remains is acceptable.

Method
------
1. **Functional insufficiencies** are either *specification insufficiencies* (the intended behaviour itself is
   unsafe in some situation, e.g. constant-curvature path extrapolation) or *performance insufficiencies* (a
   component is not accurate enough, e.g. pedestrian position error).
2. Each known unsafe scenario below names its **triggering condition**, the hazardous event it can lead to, the
   **evidence** that it exists (with numbers), the **measure** taken, the **residual risk** and a **decision**:

   - *mitigated*: a measure is implemented and verified; what remains is stated;
   - *accepted*: no further measure in this project; the reason is stated (out of scope, covered by another
     mechanism, or a known limit of the demonstration);
   - *open*: the residual risk is not acceptable as it stands; further work is needed.

3. Each scenario is a ``sot`` need linked to the safety goals it affects (``:affects:``) and to the requirements
   that address it (``:addressed_by:``). The traceability gate in docs CI checks that every scenario has a
   decision and a goal, that every *mitigated* scenario names a requirement, and it lists the open ones.

Known unsafe scenarios (area 2)
-------------------------------

.. sot:: Ego path wrongly predicted in curves and at curve transitions
   :id: SOT_01
   :decision: mitigated
   :affects: SG_01, SG_02
   :addressed_by: REQ_SYS_019, REQ_SYS_018

   **Type:** specification insufficiency (path = constant curvature from yaw rate / speed, extrapolated 30-60 m).
   **Triggering condition:** curve entry or exit, lane change, steering corrections; parked or adjacent vehicles
   close to the predicted path. **Hazards:** HE-01 (full braking for a parked car that is not in the path) and
   HE-04 (own lead vehicle appears off-centre, braking late).
   **Evidence:** on 979 real nuScenes CAN streams the p95 lateral error of the predicted path is 0.73 / 1.95 /
   3.94 / 6.98 / 10.8 m at 20 / 30 / 40 / 50 / 60 m (0.31-3.79 m above 50 km/h), about 4 times the error predicted
   beforehand; in CARLA the pass-through scenario at 80 km/h on a curved road ended in full braking (9 m/s2)
   with the required-deceleration rule (ADR-0021); the same error put the own stopped lead 0.8-1.1 m off-centre.
   **Measure:** path-uncertainty gate (ADR-0022): full braking from the required-deceleration rule only for
   objects confirmed in the path under a curvature uncertainty of 0.0015 1/m (p90 of the measured error);
   otherwise warning and at most 2 m/s2 pre-braking, below the 0.25 g limit.
   **Residual risk:** about 10 % of real curvature errors exceed the assumed uncertainty, so full braking on an
   object beside the path is still possible there; the gate delays full braking for real in-path objects that look
   off-centre (stopping margin at 80 km/h 1.31-2.02 m, run-to-run spread about 1.1 m). One road geometry, one run
   per cell. **Further work (after v1.0):** long-range path from lane and road geometry.

.. sot:: Oncoming vehicles swept by the predicted path
   :id: SOT_02
   :decision: accepted
   :affects: SG_01, SG_02
   :addressed_by: REQ_SYS_019

   **Type:** specification insufficiency. **Triggering condition:** turning or curving with oncoming traffic
   30 m ahead. **Hazard:** HE-01. **Evidence:** in the 150-drive replay campaign two of three activations of the
   curved-path AEB were oncoming cars (scene-0106 warning, scene-1062 full braking at night in the wet); the
   straight path did the same in left and right turns (scene-0221, scene-0093). **Measure:** objects with a
   longitudinal velocity below -2 m/s are ignored (``ignore_oncoming``, Week 10); both drives then show no
   activation. **Residual risk and reason for accepting:** no reaction to a head-on threat at all, and a track with
   a wrong velocity estimate below -2 m/s would be ignored too. Head-on collisions are outside the FMVSS 127
   scenarios this function stands in for; production handles them separately. Chosen after looking at these
   drives, so the gain is exploratory.

.. sot:: Pedestrian position error near crossings
   :id: SOT_03
   :decision: open
   :affects: SG_01, SG_02
   :addressed_by: REQ_SYS_010, REQ_SYS_011

   **Type:** performance insufficiency of the detector. **Triggering condition:** pedestrians walking beside the
   path at crossings, at low speed. **Hazards:** HE-02 (braking for a pedestrian beside the path) and HE-05
   (pedestrian in the path judged outside). **Evidence:** 90 % position radius of pedestrians 2.3-3.3 m at every
   range against a corridor of +-1 m; the one braking left in the campaign after ``ignore_oncoming`` (scene-0003,
   13 km/h, full braking on a pedestrian-sized target with the visible pedestrians just beside it); lateral
   prediction made it worse (5 / 3 activations instead of 3 / 2) and was not ported. **Residual risk:** one
   nuisance braking in 35 min above 10 km/h (95 % interval up to 9.5 per hour). **Needed:** better pedestrian
   localisation, or an in-path test that uses the uncertainty for vulnerable road users.

.. sot:: Partial lens blockage and water on the lens
   :id: SOT_04
   :decision: open
   :affects: SG_01, SG_02
   :addressed_by: REQ_SYS_002, REQ_SYS_012, REQ_SYS_015

   **Type:** performance insufficiency of the detector and of the monitor. **Triggering condition:** mud, snow,
   a leaf or water drops covering part of the lens. **Hazards:** HE-01 (false positive on the corrupted image,
   seen on the real rain drive scene-0915) and HE-04 / HE-05 (objects behind the blocked area missed).
   **Evidence:** single-frame monitor AUROC 0.58 for blockage and 0.51 for water at severity 3; with the temporal
   check (ADR-0023) a 50 % blockage is reported after 1.40 s (7 of 7) but a 35 % blockage only in 3 of 7 drives;
   mAP retention at severity 3 below the 80 % target for blockage (0.78). **Measure:** temporal blockage check ->
   DEGRADED -> warning only (REQ_SYS_015). **Residual risk:** up to 1.4 s of normal operation on a blocked image
   (REQ_SYS_002 asks for 300 ms; TEST_SYS_002 failed), smaller blockages may go unreported, water is not covered by
   the temporal check (moving drops change the image). **Needed:** a decision on the requirement (method limit vs
   faster detection), and a water check.

.. sot:: Position uncertainty under-covers rare object types
   :id: SOT_05
   :decision: open
   :affects: SG_01, SG_02
   :addressed_by: REQ_SYS_011

   **Type:** performance insufficiency of the uncertainty calibration. **Triggering condition:** trucks and buses
   close ahead (and other rare class / range cells). **Hazards:** the corridor test and the path gate trust the
   90 % radius; when the real error is larger, an object beside the path can be taken as in it (HE-01) or the
   reverse (HE-04). **Evidence:** coverage averages 89.8 % but 5 of 12 cells are below 88 %, truck/bus at 0-15 m
   71.3 % (calibrated and tested on different recordings: shift between recordings). TEST_SYS_011 failed.
   **Needed:** more calibration data per cell or a margin for rare cells; the radii are used unchanged so far.

.. sot:: Degraded mode trades braking for warnings
   :id: SOT_06
   :decision: accepted
   :affects: SG_02
   :addressed_by: REQ_SYS_015, REQ_SYS_017

   **Type:** specification decision with a known cost. **Triggering condition:** any degradation the monitor
   reports (low sun, blur, a lost sensor). **Hazards:** HE-04 / HE-05 while degraded. **Evidence:** in the
   monitor-off / monitor-on study (scene-0003) faulty input made the AEB brake without a warning in 2 of 3 faults;
   with the monitor on, all three gave one warning and no braking. **Reason for accepting:** braking on data known
   to be degraded is the larger risk (SG_01 is ASIL C, SG_02 ASIL A); the driver stays responsible (C1 in the
   HARA). The single-sensor fallback keeps objects available for the warning after a total sensor loss.

.. sot:: Monitor false alarms reduce availability
   :id: SOT_07
   :decision: open
   :affects: SG_02
   :addressed_by: REQ_SYS_002

   **Type:** performance insufficiency of the monitor. **Triggering condition:** night scenes, bright sunny
   scenes, camera frames delivered irregularly. **Hazard:** a false DEGRADED switches automatic braking off
   (HE-04 / HE-05). **Evidence:** calibrated single-frame false alarms 1.8 % of frames (day 1.1 %,
   night 8.3 %); saturated share on the clean replay peaks at 0.085 against a limit of 0.097 (about 12 % margin);
   the thresholds were calibrated on cached images, not on the node's decode and resize; in CARLA the camera
   arrived with gaps above 0.25 s in 3 of 4 runs, which the stream watchdog reports as camera loss.
   **Needed:** calibrate on the node pipeline (day / night), and handle the simulator's camera timing.

.. sot:: Start-up with camera-only output
   :id: SOT_08
   :decision: accepted
   :affects: SG_01, SG_02
   :addressed_by: REQ_SYS_017

   **Type:** specification insufficiency. **Triggering condition:** the stack starting. **Hazards:** HE-01 /
   HE-04 with the weaker camera-only model (car velocity error 2.83 m/s camera-only vs about 0.8 m/s fused).
   **Evidence:** 7 camera-only frames per drive in the fallback replays, until the first radar features arrive.
   **Reason for accepting:** at start-up the vehicle is normally below 10 km/h, where the AEB is off.
   **Condition:** a restart while driving is not covered; the radar should be reported as "not yet available"
   rather than lost.

.. sot:: Lower road friction in rain
   :id: SOT_09
   :decision: open
   :affects: SG_02
   :addressed_by: REQ_SYS_018

   **Type:** specification insufficiency (light to moderate rain is in the ODD). **Triggering condition:** wet
   road. **Hazard:** HE-04 (the staging triggers full braking at a required deceleration of 6 m/s2 and requests
   9 m/s2; on a wet road less may be available). **Evidence:** the CARLA sweep covered a weaker brake (8 m/s2,
   still stopped 21 of 21 with at least 3.38 m) but no wet-road friction; the feasibility study found no reliable
   way to estimate road wetness from this data, so no estimate relaxes braking. **Needed:** a stopped-lead sweep
   with lower friction (CARLA wheel friction) to find the speed above which the staging no longer avoids the
   collision.

.. sot:: Function used above the ODD speed
   :id: SOT_10
   :decision: mitigated
   :affects: SG_01, SG_02
   :addressed_by: REQ_SYS_016

   **Type:** specification insufficiency found by the HARA (no speed limit was implemented; the 80 km/h CARLA runs
   ran with the function active). **Measure:** ``OddCheck`` and the ego-motion watchdog (Week 13): above 70 km/h
   UNAVAILABLE after 28 ms, ego motion lost after 201 ms, on injected replays. **Residual risk:** both-sensors-lost
   case and a real drive above 70 km/h not yet run (TEST_SYS_016 partial).

.. sot:: Simulated perception differs from real perception
   :id: SOT_11
   :decision: accepted
   :affects: SG_01, SG_02
   :addressed_by: REQ_SYS_018, REQ_SYS_019

   **Type:** insufficiency of the validation evidence, not of the function. **Evidence:** on CARLA images the
   detector found 46-79 % of cars with a forward bias of 1.3-1.6 m (ADR-0019). **Consequence:** the closed-loop AEB
   evidence is at object level (ground-truth objects); it shows the decision and braking logic, not what the real
   perception would cause in the loop. **Reason for accepting:** perception accuracy is validated on real data
   (replay), behaviour in simulation; the split is stated wherever the results are quoted. Sensor-level runs with
   failure attribution remain open.

.. needtable::
   :types: sot
   :columns: id, title, decision, affects, addressed_by
   :style: table

Unknown unsafe scenarios (area 3)
---------------------------------
Two of the scenarios above were unknown until a test found them, which is the point of exploring beyond the
specified test cases:

- **SOT_02** (oncoming cars) came out of the open-ended replay campaign over 150 validation drives; no specified
  test had an oncoming car;
- **SOT_01** (curve) came out of the CARLA false-activation scenario on a curved road that was meant to be a
  straight-road check; it was then measured on 979 real drives.

The strategy for finding more:

- replay every drive available, not only selected scenes (150 validation drives so far; the camera rate of the
  campaign is 2 Hz, which can miss short activations);
- inspect every activation with its scene figure before deciding (done for all campaign activations);
- sweep scenario parameters in CARLA (speed, brake variant, road geometry) rather than one run per test case;
- keep the fault-injection library as the catalogue of triggering conditions, and add a model for every new
  condition found.

Validation target and how far the evidence goes
-----------------------------------------------
ISO 21448 asks for an acceptance criterion for the residual risk and enough validation to show it is met. For
unintended full braking (SG_01) the argument here is:

- **Observed:** after the changes, 1 nuisance braking in 35.1 min of real driving above 10 km/h (exploratory: the
  rule was chosen after looking at these drives), 95 % interval up to 9.5 per hour; 0 brakings at or above 0.25 g
  in 4 CARLA false-activation runs.
- **What a rate target would need:** with no event observed, showing a rate below *λ* with 95 % confidence takes
  about 3 / *λ* hours of representative driving. An illustrative target of one unintended full braking per
  10\ :sup:`5` h would need about 3 × 10\ :sup:`5` h; this project has well under one hour of real data. **A
  statistical argument for SG_01 is therefore out of reach**, and is not claimed.
- **What the argument rests on instead:** mechanisms that bound what an error can do (the path gate limits braking
  on uncertain objects to 2 m/s2; degraded or unavailable input allows warnings only; outside the ODD the function
  is off), each verified by targeted tests, plus the open-ended exploration above. The open items in the table are
  the parts of that argument that are not complete.

Limits of this analysis
-----------------------
- Built from the evidence the project already had; the list is not complete, and frequencies are not estimated.
- One test road in simulation, one drive for several replay studies, one run per scenario cell.
- The campaign drives were also used to choose the measures, so they do not validate them; fresh drives or
  scenarios are needed for that.
