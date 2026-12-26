Feasibility report: road-condition (wet road) estimation
========================================================

:Status: Research spike, not a released function. Both hypotheses fail to qualify for use in braking.
:Data: nuScenes ``v1.0-trainval`` + CAN bus expansion (850 scenes, 2 vehicles: n008 Boston, n015 Singapore)
:Labels: weak, scene level: "wet" if the scene description mentions rain, "night" if it mentions night
:Reproduce: ``tools/ego/grip_feasibility.py``; ``tools/perception/wetness_feasibility.py`` and
            ``tools/perception/wetness_feasibility.py --split day``
:Method: success criteria written into each tool **before** the first run on the full dataset, each with
         at least one control designed to expose a shortcut

Motivation
----------

A braking function that knows the road is wet can plan for a longer stopping distance. Two independent
ways to know were tested: from vehicle dynamics (tyre slip measured on CAN) and from the front camera.

Summary
-------

.. list-table::
   :header-rows: 1

   * - Hypothesis
     - Pre-registered criterion
     - Result
     - Verdict
   * - H1a: slip slope is measurable from CAN
     - valid fits, median R^2, correct sign
     - 493/598 drive segments fit, median R^2 0.73, sign correct 492/493
     - GO
   * - H1b: slip slope is lower on wet roads
     - wet < dry within each vehicle (one-sided test), night control shows no effect
     - wet is **higher**: n008 283 vs 205, n015 267 vs 210 N m/%; night also higher (n015 306 vs 199)
     - NO-GO
   * - H2: camera detects wet roads (official scene split)
     - overall >= 0.85, within n008 >= 0.80, beats brightness by >= 0.10, day and night >= 0.75
     - overall 0.992, n008 1.000, brightness 0.886, day 1.000, night 0.611
     - NO-GO (night), and see H2 leak check
   * - H2 leak check: unseen rainy days (day-grouped 5-fold CV)
     - not pre-registered (added after H2 looked too good)
     - only **2 rainy days** in the dataset; cross-day AUROC 0.854 and 0.900, brightness flips (0.230, 0.179)
     - INCONCLUSIVE (2 independent weather events)

H1: tyre slip slope from vehicle dynamics
-----------------------------------------

The slope of drive torque against wheel slip (the "slip slope") is a classic friction indicator
(Gustafsson). It was fitted per drive segment from wheel speed, vehicle speed and motor torque on CAN.

* The signal itself is clearly measurable (H1a GO).
* It does **not** indicate wet roads: in rain the slope is higher, not lower. The night control explains
  why: the slope is also higher at night, without rain. Both conditions mean cooler tyres, and tyre
  temperature (and pressure) change tyre stiffness far more than a wet surface does at the low slip
  levels of normal driving.
* Known limitation of the analysis: the control used a one-sided test, so it reported "control OK"
  although night showed a large effect in the opposite direction. Two-sided tests are an open item.

.. figure:: figures/grip_feasibility.png
   :width: 100%

   Slip-slope fits, dry vs rain distributions per vehicle, and fit quality (night comparison in the text).

H2: wet road from the front camera
----------------------------------

Linear probe: frozen ImageNet ResNet-18 features (224 x 400, every 4th keyframe, 8,537 frames) and a
logistic regression, against a 9-feature brightness/colour baseline. Scored by scene-level AUROC.

**Official split.** Near-perfect in daylight, weak at night (3 wet night scenes only).

**Leak check.** nuScenes splits by scene, but scenes from the same drive on the same day share light,
streets and weather. Grouping by vehicle and recording day showed the whole dataset contains only two
rainy days (n008 on 2018-09-18 with 149 wet scenes, n015 on 2018-11-21 with 16). Each informative fold
therefore trains on one rainy day and tests on the other:

.. list-table::
   :header-rows: 1

   * - Fold
     - Trained on
     - Tested on
     - CNN AUROC
     - Brightness AUROC
   * - 0
     - n015 rainy day (Singapore)
     - n008 rainy day (Boston)
     - 0.854
     - 0.230
   * - 1
     - n008 rainy day (Boston)
     - n015 rainy day (Singapore)
     - 0.900
     - 0.179

The camera signal transfers across a new day, vehicle and city, and is not explained by brightness
(which inverts between cities). But two independent weather events cannot validate a safety function,
and scene-level rain labels cannot separate a wet road from raindrops on the lens or an overcast sky.

Pooled AUROC across the five folds (0.499) is **not** meaningful: it mixes five differently calibrated
models and inverts on day-batched labels. Only per-fold scores are reported as evidence.

.. figure:: figures/wetness_feasibility.png
   :width: 100%

   Official scene split: ROC curves and scene-level AUROC by subset.

Lessons
-------

1. **Evidence counts independent events, not samples.** 1,669 wet frames were two rainy days. A
   scene-level split gave a false 0.99; pooling fold models gave a false 0.50.
2. **Every criterion needs a control that can fail.** The night control is what exposed the
   tyre-temperature confound in H1.
3. **Plausible physics is not validation.** Slip slope is the textbook friction cue, but at normal
   driving slip it measures the tyre, not the road.

Decision and design consequence
-------------------------------

No road-condition estimate from this project is used to relax braking. The braking logic assumes a wet
road unless a validated estimate says otherwise (fail-safe default; to be captured as a requirement
when the braking consumer is specified).

Future work: validate H2 on a dataset with many independent rainy days and better surface labels
(for example Boreas: one route driven repeatedly for over a year in rain and snow, with camera, lidar
and scanning radar); add two-sided control tests to H1.
