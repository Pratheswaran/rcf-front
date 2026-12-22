Operational Design Domain (ODD)
===============================

The ODD defines the conditions under which RCF-Front is designed and
validated to work. Outside the ODD, the health monitor shall report the
function as unavailable rather than produce untrusted output.

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Dimension
     - Inside the ODD
     - Outside the ODD
   * - Road type
     - Urban and suburban streets, arterial roads
     - Off-road, parking garages, construction zones
   * - Ego speed
     - 0-70 km/h
     - Above 70 km/h (not covered by the validation data)
   * - Perception zone
     - Forward sector, 0-50 m range, about ±32° azimuth
     - Rear, side, beyond 50 m
   * - Object classes
     - Car, truck/bus, pedestrian, cyclist
     - Animals, debris, unusual vehicles (tracked only as unknown, if at all)
   * - Lighting
     - Day, dusk, night with street lighting
     - Unlit roads at night, direct low-sun glare (handled as a triggering condition)
   * - Weather
     - Dry, light to moderate rain
     - Snow, fog, heavy rain, ice on sensors
   * - Sensor state
     - Calibrated sensors; radar yaw misalignment up to ±3°
     - Physically damaged or displaced sensors

Validation data coverage
------------------------
.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Dataset
     - What it covers in this ODD
   * - View-of-Delft
     - Urban, vulnerable-road-user-heavy traffic with a 3+1D radar; primary 4D radar benchmark
   * - nuScenes (front sensors + CAN bus)
     - Urban driving in Boston and Singapore, day and night, rain; CAN data for ego-motion
   * - MAN TruckScenes (mini)
     - Different radar and mounting; used only for cross-domain generalisation checks
   * - CARLA simulation
     - Closed-loop scenarios and fault injection; validates system behaviour, not real-world accuracy
