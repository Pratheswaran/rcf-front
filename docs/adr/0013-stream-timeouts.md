# ADR-0013: Stream-loss timeouts of 250 ms, taken from measured sensor gaps

- **Status:** Accepted (verification: Week 11 fault-injection campaign)
- **Date:** 2026-12-30

## Context
REQ_SYS_017 asked for a fallback when the camera or the radar is lost "for more than 200 ms", and
REQ_SYS_016 for the function to become unavailable when both are missing for more than 200 ms. The 200 ms
came from the per-frame debounce (2 frames at 10 Hz) and was not checked against real sensor timing.

The first fault-injection campaign (Week 11 report) found the stream watchdog too slow (camera stream stop
detected after 563 ms, radar stream stop after 548 ms, REQ_SYS_002 asks for 300 ms). Before choosing new
timeouts, the time between consecutive messages was measured on every nuScenes trainval drive
(`tools/eval/stream_timing_study.py`, metadata only):

| Stream | Gaps | Median | Longest | Gaps > 200 ms | Gaps > 250 ms |
|---|---|---|---|---|---|
| CAM_FRONT | 197,465 | 100 ms | 300 ms | 41 | 2 |
| RADAR_FRONT | 221,861 | 75 ms | 231 ms | 4 | 0 |

The camera recording drops single frames now and then, so gaps of 150 to 250 ms occur on normal drives.
A 200 ms trigger would have fired 41 times in about 4.5 hours of driving (about 9 fallbacks per hour)
without any sensor fault.

## Decision
1. Stream-loss timeouts are **250 ms** (about three nominal frame periods) for both the camera and the
   radar stream. In the data, only 2 of 197,465 camera gaps and no radar gap exceed this, and those 2
   are real outages of three or more frames.
2. A stream timeout enters the fallback at once. The timeout itself is the persistence check, so it is
   not debounced again (in the first campaign, debouncing it again had doubled the latency).
3. REQ_SYS_017 and the sensor part of REQ_SYS_016 change from 200 ms to 250 ms. Losses that frames
   still show (black or frozen frames, no radar detections) keep the 2-frame debounce and are detected
   faster than this.
4. REQ_SYS_002 (report degradation within 300 ms of onset) is unchanged and remains the latency
   requirement that is verified.

## Consequences
- Measured after the change, on fault-injected replays: camera stream stop detected after 215 ms, radar
  stream stop after 177 ms, black frames after 142 ms, a frozen image after 143 ms. All are within
  REQ_SYS_002.
- An outage shorter than 250 ms rides through on the fused model, which handles a missing frame.
- Hardware with a different frame rate needs its own gap measurement. On 2 Hz keyframe-only
  recordings the camera timeout is raised by a node parameter (0.9 s in the replay studies).
- The ego-motion timeout in REQ_SYS_016 (200 ms) is not covered by this ADR and is not yet implemented.

## Alternatives rejected
- **Keep 200 ms:** meets the old wording but would cause about 9 fallbacks per hour of normal driving
  in this data, each one limiting the AEB to warnings for at least half a second.
- **Longer timeout (300 ms or more):** no false triggers at all in the data, but a camera stream stop
  would then be detected only after about 300 ms, at the limit of REQ_SYS_002.
- **Keep the requirement and ignore the conflict:** the requirement would be met in tests but would
  not hold on real drives.

## Note on process
The requirement changes after a measurement, and that is stated openly here and in the Week 11 report.
The new value comes from data that existed before the campaign (the recording timestamps), not from the
campaign's own latency results.
