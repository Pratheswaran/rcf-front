# ADR-0014: CARLA runs on Town04 at low quality to fit the 8 GB GPU budget

- **Status:** Accepted
- **Date:** 2026-12-30

## Context
ADR-0002 chose CARLA 0.9.16 (Unreal Engine 4) at low quality, off-screen, in synchronous mode, so that
closed-loop simulation runs on the same 8 GB GPU as the deployed perception stack. The GPU memory CARLA
actually takes had not been measured. It was measured with the `carlasim/carla:0.9.16` Docker image,
off-screen, with a clean server start per map (`tools/carla/carla_vram_probe.py`; idle GPU 218 MiB of
8,188 MiB; median of 10 readings after 20 s of settling; two runs each):

| Map | Quality | CARLA GPU memory | Left for the pipeline |
|---|---|---|---|
| Town10HD_Opt (default) | Epic (default) | 6,121 MiB (single reading) | about 2.0 GB |
| Town10HD_Opt | Low | 5,045 / 5,032 MiB | about 2.9 GB |
| **Town04** | **Low** | **2,840 / 2,851 MiB** | **about 5.1 GB** |

Lowering the quality saved only about 0.8 GB; the map itself dominates. Two predictions written before the
runs were wrong: 2.5-4 GB for Town10HD at low quality, and 3.5-4.5 GB for the highway maps.

The image contains Town01-05 and Town10HD (with `_Opt` variants). Town06 and Town07 are in a separate map
pack and are not used. Passing a map name on the server command line was ignored by this image; maps are
loaded through the client (`client.load_world`). Town04 is measured after a start on Town10HD, so its
number may include a small leftover from that map, which only overstates it.

## Decision
1. Closed-loop simulation uses **Town04** (multi-lane highway with long straight sections, suited to
   FMVSS 127 style lead-vehicle tests) at **low quality, off-screen**, loaded by the client.
2. CARLA's GPU budget is **4 GB**, leaving at least 4 GB for the TensorRT engine, image decoding and the
   safety monitor. A scenario or map change that exceeds it needs a new measurement.
3. All scenario runs use synchronous mode with a fixed time step, so CARLA renders only on request.

## Consequences
- About 5 GB stays free for the deployed stack during closed-loop runs.
- In asynchronous mode the server keeps the GPU at 96-99 % load on every map; latency measured under
  simulation load is only meaningful in synchronous mode, which is checked when the first scenario runs.
- Urban scenarios (crossing pedestrians) need a Town04 junction or a separately measured map.

## Alternatives considered
- **Town10HD_Opt at low quality:** rejected; 4.9 GB leaves under 3 GB for the pipeline.
- **Town06 (long highway):** not in the image; would need an extra 10+ GB download for no measured gain.
- **Town01:** smallest town but no highway, so it cannot host the high-speed AEB scenarios; its map switch
  also timed out once.
