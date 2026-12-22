Test Specification
==================

.. test:: Replay latency measurement
   :id: TEST_SYS_001
   :status: planned
   :verifies: REQ_SYS_001

   Replay 10 nuScenes-front scenes through the full ROS 2 graph and record
   sensor-to-object-list latency; pass if p99 <= 100 ms.
