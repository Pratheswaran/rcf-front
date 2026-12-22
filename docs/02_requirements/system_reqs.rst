System Requirements
===================

.. req:: End-to-end perception latency
   :id: REQ_SYS_001
   :status: draft
   :asil: QM
   :verification: test
   :rationale: AEB/ACC functions need fresh object data every control cycle.

   The system shall publish the fused object list within 100 ms (p99) of the
   sensor timestamp, at a rate of at least 10 Hz.

.. req:: Sensor degradation detection
   :id: REQ_SYS_002
   :status: draft
   :asil: B
   :verification: test
   :rationale: SOTIF requires detecting triggering conditions that degrade perception.

   The system shall detect camera blockage and radar dropout and report a
   degraded health state within 300 ms of onset.
