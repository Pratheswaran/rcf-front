Hazard analysis and risk assessment (simplified)
================================================

:Purpose: derive the safety goals and their ASILs that the requirements and tests trace to (ISO 26262-3,
          clause 6, simplified), so that every requirement says why it matters and how much rigour it needs
:Status: draft, Week 13. Illustrative: exposure and controllability are engineering estimates, not values from
         field data or controllability studies; a production HARA would be done for the vehicle function by the
         OEM and the Tier 1 together.

.. note::
   RCF-Front is a perception item. Hazards only exist at vehicle level, so the analysis is done for the function
   it feeds: a forward collision warning and automatic emergency braking function (the demonstration AEB
   consumer stands in for it). Malfunctions of the perception (a phantom or misplaced object, a missed object,
   unreported degradation) are analysed through what that function then does.

Method
------
Each hazardous event combines a malfunctioning behaviour with an operational situation from the ODD
(:doc:`../00_item_definition/odd`). Severity S, exposure E and controllability C follow ISO 26262-3 Annex B; the
ASIL follows from its Table 4. The deceleration level that separates a nuisance from a hazard is taken from
FMVSS 127 S5.3: automatic braking of at least 0.25 g without a real obstacle counts as a false activation.

Hazardous events
----------------

.. list-table::
   :header-rows: 1
   :widths: 9 28 22 6 6 6 7 16

   * - ID
     - Malfunction -> vehicle behaviour
     - Situation
     - S
     - E
     - C
     - ASIL
     - Rationale
   * - HE-01
     - Phantom, misplaced or wrongly predicted in-path object -> unintended automatic full braking
     - Road at 50-70 km/h with a following vehicle
     - S2
     - E4
     - C3
     - **C**
     - Rear-end collision at moderate speed difference; braking of up to 9 m/s2 within about 1 s cannot be
       anticipated by the following driver
   * - HE-02
     - Same, at low speed
     - Urban traffic below 30 km/h, following vehicle
     - S1
     - E4
     - C2
     - A
     - Low collision speed; following drivers usually keep a short gap but can react
   * - HE-03
     - Unnecessary warning only (FCW without braking)
     - Any
     - S0
     - E4
     - C0
     - QM
     - No physical harm; a nuisance that erodes trust (tracked as a KPI, not a safety goal)
   * - HE-04
     - Stopped or slower in-path vehicle not detected, detected late or placed wrongly -> no or late braking
     - Approach to a stopped vehicle within the ODD, driver inattentive
     - S3
     - E3
     - C1
     - A
     - Frontal collision up to 70 km/h; the driver remains responsible for braking (driver assistance), so most
       drivers control the situation without the function
   * - HE-05
     - Pedestrian or cyclist in the path not detected -> no or late braking
     - Urban crossing within the ODD, driver inattentive
     - S3
     - E3
     - C1
     - A
     - As HE-04, for vulnerable road users

Unreported sensor degradation is not a separate hazard: it is a cause of HE-01 (braking on corrupted data) and of
HE-04 / HE-05 (missed objects), and is handled under both safety goals.

Safety goals
------------

.. sg:: Avoid unintended automatic braking
   :id: SG_01
   :asil: C
   :rationale: HE-01 (ASIL C), HE-02 (ASIL A).

   The function shall not request automatic braking of 0.25 g or more when no object is in or entering the
   vehicle's path, including when a sensor is degraded or lost.

.. sg:: Detect in-path collision partners in time
   :id: SG_02
   :asil: A
   :rationale: HE-04, HE-05 (ASIL A).

   Within the ODD, the perception shall detect a stopped or slower vehicle, a pedestrian or a cyclist in the
   vehicle's path early enough for the function to avoid the collision or reduce its speed.

.. needtable::
   :types: sg
   :columns: id, title, asil, satisfies_back as "Satisfied by"
   :style: table

ASIL allocation
---------------
**SG_01 (ASIL C) by decomposition.** A learned detector cannot be argued to ASIL C from its development
alone (ISO/PAS 8800). The intended architecture therefore decomposes SG_01 into *C(C)* for the safety mechanisms
that stop an erroneous object list from turning into braking, and *QM(C)* for the learned detection chain:

- the safety monitor and its modes (:need:`REQ_SYS_002`, :need:`REQ_SYS_015`, :need:`REQ_SYS_016`), running as
  a separate node on the raw camera image, independent of the monitored chain (freedom from interference,
  ADR-0011);
- the ego-motion consistency monitor (:need:`REQ_SYS_008`; C++ ``radar_health_node``, independent of the EKF,
  INCONSISTENT -> DEGRADED in the safety monitor);
- the AEB plausibility logic: confirmation timer, oncoming objects ignored, the path-uncertainty gate
  (:need:`REQ_SYS_019`, ADR-0022).

Requirements of the safety mechanisms carry ASIL C; requirements on detection performance carry ASIL A from
SG_02. ``asil`` on each requirement is the ASIL it inherits; the decomposition is recorded here because the
requirement field holds a single letter.

**SG_02 (ASIL A)** is allocated to the detection chain (detection, tracking, time alignment, ego motion) and to
the single-sensor fallback that keeps it available after a sensor loss (:need:`REQ_SYS_017`).

Limits of this analysis
-----------------------
- Exposure and controllability are estimates; they were not derived from traffic data or driver studies.
- The demonstration code was not developed to an ASIL C process (no independent reviews, no MISRA / AUTOSAR
  C++ compliance, no qualified tools). The decomposition states the architecture a production version would need.
- Only the forward FCW/AEB use is analysed; ACC (also fed by the object list) would add hazards (unintended
  acceleration after a missed lead vehicle).
- Fault tolerant time intervals are not derived; the 300 ms detection target of :need:`REQ_SYS_002` is a design
  value, not an FTTI.
