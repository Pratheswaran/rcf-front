Dataset record: nuScenes-mini, front sensors
============================================

:Status: draft (Week 2)
:Dataset: nuScenes ``v1.0-mini`` + CAN bus expansion (CC BY-NC-SA 4.0, see ``NOTICE``)
:Sensors used: ``CAM_FRONT`` (1600 x 900, ~12 Hz), ``RADAR_FRONT`` (Continental ARS408, 2D, ~13 Hz), CAN ``pose`` and ``zoe_veh_info``
:Scope: 10 scenes, 404 labelled samples (keyframes at 2 Hz); perception zone 0-50 m, +/-32 deg (see :doc:`../00_item_definition/odd`)
:Reproduce: ``make docker-run CMD="python tools/data/front_stats.py --version v1.0-mini"`` and
            ``make docker-run CMD="python tools/data/radar_accum_study.py --version v1.0-mini"``

Purpose
-------
Know the data before training on it: how the sensors behave, what the radar can and cannot see,
and which requirements these facts support. This record follows the spirit of ISO/PAS 8800
(data properties, known limitations, traceability to requirements).

Finding 1: radar and camera are not synchronised
------------------------------------------------
* Camera minus radar timestamp: mean **-35.2 ms**, \|lag\| p95 **67.8 ms**, max **72.1 ms** (radar usually newer).
* The lag is spread almost evenly over one radar cycle (~77 ms), as expected for free-running sensors.
* At 50 km/h, 72 ms is about **1 m** of ego travel, enough to misplace a pedestrian laterally in a turn.
* **Supports** :need:`REQ_SYS_006`. The loader moves radar points to the camera timestamp through the world frame
  (``perception/rcf/data/nuscenes_front.py``).

Finding 2: one radar scan is very sparse
----------------------------------------
* Points per scan: mean **60** (min 28, max 80); inside the camera view: mean **49**; inside the perception zone: mean **23**.
* For comparison the camera image has 1.44 million pixels.

Finding 3: what one radar scan misses
-------------------------------------
Share of labelled objects in the zone with at least one radar point inside the box footprint (0.5 m margin, bird's-eye view):

.. list-table::
   :header-rows: 1

   * - Class
     - Objects
     - All
     - 0-10 m
     - 10-20 m
     - 20-30 m
     - 30-40 m
     - 40-50 m
   * - car
     - 1422
     - 66%
     - 54%
     - 92%
     - 72%
     - 59%
     - 46%
   * - truck / bus
     - 160
     - 94%
     - 100%
     - 100%
     - 98%
     - 93%
     - 90%
   * - pedestrian
     - 897
     - 28%
     - 14%
     - 39%
     - 31%
     - 23%
     - 15%
   * - cyclist
     - 213
     - 47%
     - 100%
     - 55%
     - 49%
     - 38%
     - 39%

.. image:: figures/front_stats_v1.0-mini.png
   :width: 100%

* Radar alone would **miss about 7 of 10 pedestrians**. Pedestrian detection must rely mainly on the camera,
  with radar adding range and velocity. **Supports** :need:`REQ_SYS_010` and the fusion architecture.
* Open question: cars at 0-10 m (54%) are hit less often than at 10-20 m (92%). Candidate causes: partial
  visibility at the zone edge close to the car, radar near-field filtering. To be investigated.

Finding 4: stacking radar scans
-------------------------------
Hit rate per class and an on-target ratio for moving objects (points inside the box / points within 3 m of it):

.. list-table::
   :header-rows: 1

   * - Variant
     - Points in zone
     - Car
     - Truck/bus
     - Pedestrian
     - Cyclist
     - On-target (moving)
   * - 1 scan
     - 23
     - 66%
     - 94%
     - 28%
     - 47%
     - 53%
   * - 3 scans, ego-motion compensated
     - 68
     - 78%
     - 97%
     - 43%
     - 62%
     - 53%
   * - 5 scans, ego-motion compensated
     - 112
     - 82%
     - 98%
     - 52%
     - 69%
     - 50%
   * - 5 scans, ego + Doppler velocity
     - 112
     - 82%
     - 98%
     - 52%
     - 69%
     - 53%
   * - 5 scans, no compensation
     - 113
     - 84%
     - 98%
     - 53%
     - 70%
     - 50%

.. image:: figures/radar_accum_v1.0-mini.png
   :width: 100%

* Stacking 5 scans (~0.3 s) nearly doubles the pedestrian hit rate (28% to 52%).
* Ego-motion compensation alone smears moving objects (on-target 53% to 50%); adding Doppler velocity
  propagation restores single-scan precision with five times the points.
* **Decision:** ``radar_preproc`` uses 5 scans with ego-motion + Doppler compensation.
* **Metric lesson:** the uncompensated variant scores best on hit rate because smeared points brush more boxes.
  "At least one point inside" rewards smear, so it cannot judge compensation. A position-error metric on
  high-speed segments is planned for Week 3.

Known limitations
-----------------
* nuScenes-mini is small (10 scenes); numbers show patterns, not final statistics. Re-run on the
  front-sensor subset of ``v1.0-trainval`` (stream-and-prune, ADR-0006).
* nuScenes radar is 2D (no elevation): bridges, signs and overhead structures cannot be separated from
  vehicles by height.
* Velocities from ``vx_comp``/``vy_comp`` mostly reflect the radial (Doppler) component; tangential motion is
  poorly observed.
* "Moving" uses label-derived box speed >= 1 m/s; many mini scenes contain slow or stopped traffic, which
  understates the effect of compensation.
