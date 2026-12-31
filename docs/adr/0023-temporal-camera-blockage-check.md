# ADR-0023: Camera blockage detected by tiles that stop changing while the vehicle moves

- **Status:** Accepted
- **Date:** 2026-12-30

## Context
The Week 11 fault campaign (TEST_SYS_002) did not detect a 50 % opaque lens blockage (TC-CAM-02 severity 5, the
same pattern every frame): every single-frame check passed it, because a dark smooth patch looks like a dark
smooth part of the scene. While the vehicle moves, every part of a clean image changes over time; a covered part
does not. Data before thresholds, on the monitor's own 8 x 14 tile grid (800x448, 4x4 block sums):

- `tools/eval/temporal_blockage_study.py` (nuScenes-mini, 12 Hz, 1,568 moving frames): single clean tiles stayed
  below 0.5 grey levels of change for up to 114 frames (9.5 s), frame-to-frame and over 1 s -> a per-tile rule
  would false-alarm. Prediction "clean tiles over 1 s mostly above 1.5" was wrong.
- `tools/eval/temporal_blockage_share.py`, per-frame share of stuck tiles (change over 1 s below T, tiles with mean
  grey outside 10-245 not counted). Mini: at T = 1.0 clean max 11.6 % (one drive; others <= 2.7 %), 50 % blockage
  with sensor noise (sigma 2) min 16.1 %, 35 % blockage min 8.9 %. Excluding clipped tiles changed nothing
  (prediction wrong). **Trainval, 755 drives, 23,725 moving keyframes (2 Hz, lag 2 = 1 s):** at T = 1.0 clean max
  31.2 %, 142 frames >= 15 %, runs up to 5 s -> unusable; **at T = 0.5 clean max 7.1 %, no frame >= 10 %**.

## Decision
A tile is stuck if its mean |block-grey change| against the newest frame at least 1.0 s old is below
**0.5 grey levels** and its mean grey is within [10, 245]. The camera is **blocked** when the share of stuck
tiles is at least **11 %** (between 7.1 % clean and 15.2 % blocked) for **0.5 s** of moving time; released after
0.5 s below. At or below 2 m/s the check holds its state. Blocked adds reason `cam_blocked` (bit 16) and mode
DEGRADED (a partial degradation stays on the fused model, ADR-0011). Exact integer sums, Python reference =
C++ (`TemporalBlockage`, `stuckShare`); the node takes the speed from `/ego/twist` and publishes the share and the
speed it used, so the replay check compares them frame by frame.

## Consequences
- `tools/eval/temporal_blockage_eval.py`: clean **0 alarms in 835 trainval drives (202 min moving)** and in the 10
  mini drives; 50 % blockage detected in **7 of 7** mini drives, latency 1.40 s median (max 1.45 s); 35 %
  blockage 3 of 7 (below the design limit).
- Fault campaign (scene-0061, C++ node): 50 % blockage **detected as DEGRADED after 1,396 ms** (before: not
  detected); the other six faults unchanged; 0 false alarms; C++ = Python 7/7 including the stuck share.
  REQ_SYS_002 (300 ms) is still missed for this fault: the method needs 1 s of history plus 0.5 s persistence.
  TEST_SYS_002 stays failed (6/7), now on latency instead of detection.
- Side effect: after a frozen image every tile is stuck, so the blocked flag outlasts the fallback; recovery
  542 ms vs 442 ms for the other camera-lost faults.
- Limits: blockages well below 50 % are not reliably detected; the 0.5 grey-level limit holds for sensor noise up
  to about sigma 3 on the covered area (the study assumed 2); trainval is 2 Hz keyframes (the node runs at about
  12 Hz with the same 1 s lag); a uniform scene at speed (fog, empty road at night) is the most likely false-alarm
  source outside nuScenes.

## Alternatives considered
- **Per-tile stuck counters:** rejected; clean tiles stay unchanged for seconds (study above).
- **Threshold 1.0 grey level:** rejected; clean trainval frames reached 31 % stuck tiles for up to 5 s.
- **Learned blockage classifier:** not chosen; needs labelled real blockage data the project does not have, and an
  explicit rule is easier to argue in a safety case.
- **Relax REQ_SYS_002 to fit 1.4 s:** not done here; a requirement change needs its own justification (onset
  speed of real lens contamination), left open.
