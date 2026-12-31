Design verification plan and report (DVP&R)
============================================

:Purpose: one table of what is verified, how, against which criterion, and with what result, as used in a
          programme review
:Status: generated, Week 13. ``tools/docs/dvpr_from_needs.py`` builds it from the requirements, the test
         specification and the SOTIF analysis (same source as the traceability gate and the
         :doc:`GSN safety case <../01_safety/safety_case>`); docs CI fails if it is out of date. The generator also
         fails if a test has no level or no "Pass if" criterion. Spreadsheet copy: :download:`dvpr.csv <dvpr.csv>`.

How to read it
--------------
- **Level**: *dataset* = offline evaluation on recorded nuScenes data (Python reference); *replay* = recorded drives
  through the C++ ROS 2 nodes; *simulation* = CARLA closed loop; *unit* and *analysis* as named. Golden-output unit
  tests (C++ = Python) back every C++ node but are not listed per requirement.
- **Acceptance criterion** is the test's own "Pass if" sentence, copied by the generator.
- **Result**: passed, partial (part of the criterion shown), failed (criterion not met, kept as a result) or planned.
- **SOTIF**: scenarios of the :doc:`../01_safety/sotif_analysis` that name the requirement, with their decision.

.. include:: dvpr_table.rst
