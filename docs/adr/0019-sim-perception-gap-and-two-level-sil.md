# ADR-0019: Simulation perception is a measured domain gap; AEB SIL runs at object level and sensor level

- **Status:** Accepted (supersedes decision 1 of ADR-0015)
- **Date:** 2026-12-30

## Context
First live runs of the unchanged production pipeline on CARLA (`tools/carla/run_sim_pipeline.sh`: adapter ->
radar_preproc -> fusion_trt, simulation driver -> ego_motion; 8 vehicles in the neighbouring same-direction
lanes; ground truth on `/sim/gt_vehicles`; scored by `tools/carla/pipeline_check.py`, Town04, 60 s each):

| Quantity | Result |
|---|---|
| Frames with detections | 98.8-99.1 % |
| fusion_trt own processing | 16-18 ms median, 24-27 ms p99 (engine 4-5.5 ms) |
| Image-to-objects latency | 71 ms median, then 27 ms after the driver published vehicle signals before (not after) its real-time pacing sleep |
| GPU memory | fusion_trt_node 402 MiB (first REQ_SYS_014 measurement, limit 1.5 GB); CARLA 5,643-5,694 MiB with traffic (4.25 GB without) |
| Car recall / precision (front zone, 2 m match) | 0.786 / 0.81 overtaking traffic at 10 m/s; 0.457-0.487 / 0.49-0.55 with traffic at ego speed |
| Position bias (detection - truth) | forward -1.29 to -1.62 m at 0-20 / 20-35 / 35-50 m, lateral 0.01-0.04 m, in every run |

The bias was explained by elimination:
1. Timing: unchanged at zero relative speed (traffic at ego speed) -> rejected.
2. Frame chain: ground-truth vehicle centres drawn into the camera image with the pipeline's camera model
   (`outputs/carla/pipeline_overlay.png`) sit on the middle of every car -> driver, mounting, coordinate
   conversion and K are correct -> rejected (the 1.389 m rear-axle offset was a coincidence).
3. Remaining: the model, trained only on real nuScenes drives, misjudges CARLA's vehicles. The overlay also
   shows near vehicles (about 8-12 m) not detected and one false detection on a concrete barrier.

With traffic at ego speed, vehicles 30 m apart in one lane hide each other, and the ground truth has no
visibility filter, so that recall is pessimistic. Images: 48 of 601 lost before enlarging the socket receive
buffers (net.core.rmem_default/max 256 MB), 0-6 lost after; camera stamp gaps above 0.25 s still occur in 3
of 4 runs (max 0.4 s), i.e. CARLA delivers the 10 Hz camera unevenly in simulation time.

## Decision
14. Perception results in simulation are reported as **domain-gap measurements**, never as accuracy
    (ADR-0005 stands). Accuracy claims come from real data only.
15. AEB SIL runs at two levels:
    - **object level:** the simulation driver's ground-truth objects feed the tracker directly; this tests
      tracker, AEB, safety monitor and timing independently of the perception gap;
    - **sensor level:** the full pipeline; scenario failures are attributed (perception missed / logic)
      before they are counted.
16. CARLA's GPU budget is **6 GB measured with the scenario's traffic**, and total GPU use must stay below
    7.5 GB (measured: 5.7 GB CARLA + 0.4 GB stack). Replaces the 5 GB of ADR-0015.
17. Simulation hosts set net.core.rmem_default and rmem_max to 256 MB (DDS loses large raw images otherwise).
    Before the safety monitor runs in the loop, the uneven camera timing must be measured and handled, or
    its 250 ms camera watchdog (ADR-0013) trips on simulator behaviour.

## Consequences
- AEB logic can be verified in simulation now, without first closing the perception gap.
- Sensor-level results carry the perception gap; the attribution step keeps it from being blamed on the AEB.
- Open: visibility (occlusion) filter for the ground truth; fine-tuning a CARLA variant of the model (plan
  Week 10) would narrow the gap but is not needed for the logic tests.

## Alternatives considered
- **Fine-tune on CARLA before any AEB test:** rejected for now; it trains on the test environment and
  delays the logic tests that do not need it.
- **Only sensor-level SIL:** rejected; every perception miss would look like an AEB failure.
- **Keep the 5 GB CARLA budget by cutting traffic:** rejected; traffic is part of the scenarios, and 2.1 GB
  stays free.
