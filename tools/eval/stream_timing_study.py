"""Measure what the safety monitor's stream watchdogs and frozen-image check may assume (data before thresholds).

The Step 65 fault campaign showed two latency misses (camera stream stop 563 ms, radar stream stop 548 ms) and
an undetected frozen image. Fixing them needs three numbers that must come from data, not from guesses:

1. Camera gaps: time between consecutive CAM_FRONT frames on real drives (all trainval sweeps, from the
   nuScenes metadata, no images needed). A camera watchdog must not fire on normal gaps.
2. Radar gaps: same for RADAR_FRONT scans.
3. Frame-to-frame change: mean absolute difference of the monitor's 4x4 block-grey grid between consecutive
   real camera frames (nuScenes-mini sweeps, full rate, includes standstill). A frozen image gives exactly 0
   if the same bytes are re-sent, and a small value if a stuck frame is re-encoded; real frames must stay
   clearly above the threshold.

The metadata is parsed line by line (nuScenes JSON has one field per line), so the 2.6 M trainval
sample_data records never sit in memory as Python objects.

Example (inside the dev container):
    python tools/eval/stream_timing_study.py --out outputs/eval/stream_timing
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

FIELD = re.compile(r'^\s*"(token|timestamp|filename|next)":\s*"?([^",]*)"?,?\s*$')
CHANNELS = ("CAM_FRONT", "RADAR_FRONT")


def gaps_from_metadata(path: Path) -> dict:
    """Per channel: array of within-scene gaps [ms] following the next pointers."""
    ts = {c: {} for c in CHANNELS}
    nxt = {c: {} for c in CHANNELS}
    rec = {}
    with open(path) as f:
        for line in f:
            m = FIELD.match(line)
            if m:
                rec[m.group(1)] = m.group(2)
                if m.group(1) == "next":            # last field of a record
                    fn = rec.get("filename", "")
                    for c in CHANNELS:
                        if f"/{c}/" in fn:
                            ts[c][rec["token"]] = int(rec["timestamp"])
                            nxt[c][rec["token"]] = rec["next"]
                    rec = {}
    if not ts["CAM_FRONT"]:                         # not one field per line: fall back to a full load
        for r in json.loads(path.read_text()):
            for c in CHANNELS:
                if f"/{c}/" in r["filename"]:
                    ts[c][r["token"]] = int(r["timestamp"])
                    nxt[c][r["token"]] = r["next"]
    out = {}
    for c in CHANNELS:
        g = [ts[c][n] - t for tok, t in ts[c].items() if (n := nxt[c][tok]) and n in ts[c]]
        out[c] = np.asarray(g, dtype=np.float64) / 1e3
    return out


def grey_grid(path) -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGB").resize((800, 448), Image.BILINEAR)).transpose(2, 0, 1)
    g = img.astype(np.int64).sum(axis=0)                 # same block grid as rcf.monitor (exact integer sums)
    return g.reshape(112, 4, 200, 4).sum(axis=(1, 3)) / 48.0


def frame_diffs(root: Path, version: str) -> tuple[np.ndarray, list]:
    sd = json.loads((root / version / "sample_data.json").read_text())
    cam = {r["token"]: r for r in sd if "/CAM_FRONT/" in r["filename"]}
    heads = [r for r in cam.values() if not r["prev"]]
    diffs, scenes = [], []
    for h in heads:
        r, prev, n = h, None, 0
        while r is not None:
            p = root / r["filename"]
            if p.exists():
                g = grey_grid(p)
                if prev is not None:
                    diffs.append(float(np.abs(g - prev).mean()))
                prev, n = g, n + 1
            else:
                prev = None
            r = cam.get(r["next"])
        scenes.append(n)
    return np.asarray(diffs), scenes


def frame_diffs_bag(bag: Path) -> tuple[np.ndarray, list]:
    """Fallback when no sweeps are on disk: consecutive camera frames of a full-rate replay recording."""
    import io
    from rosbags.highlevel import AnyReader
    diffs, prev, n = [], None, 0
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic == "/camera/front/image/compressed"]
        for conn, _, raw in reader.messages(connections=conns):
            g = grey_grid(io.BytesIO(bytes(reader.deserialize(raw, conn.msgtype).data)))
            if prev is not None:
                diffs.append(float(np.abs(g - prev).mean()))
            prev, n = g, n + 1
    return np.asarray(diffs), [n]


def summary(x: np.ndarray, unit: str) -> dict:
    q = np.percentile(x, [0.1, 1, 50, 99, 99.9]) if len(x) else [np.nan] * 5
    return {"n": int(len(x)), "min": float(x.min()), "p0.1": float(q[0]), "p1": float(q[1]), "median": float(q[2]),
            "p99": float(q[3]), "p99.9": float(q[4]), "max": float(x.max()), "unit": unit}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="/datasets/nuscenes")
    ap.add_argument("--meta", default="v1.0-trainval")
    ap.add_argument("--frames", default="v1.0-mini", help="version whose CAM_FRONT sweeps are on disk")
    ap.add_argument("--bag", default="outputs/mcap/scene-0061", help="fallback source of consecutive frames")
    ap.add_argument("--out", default="outputs/eval/stream_timing")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gaps = gaps_from_metadata(root / args.meta / "sample_data.json")
    res = {}
    for c in CHANNELS:
        s = summary(gaps[c], "ms")
        over = {f">{t} ms": int((gaps[c] > t).sum()) for t in (120, 150, 200, 250, 300)}
        res[c] = {**s, "count_over": over}
        print(f"{c:<12} gaps over {s['n']:,} intervals: median {s['median']:.1f} ms, p99 {s['p99']:.1f}, "
              f"p99.9 {s['p99.9']:.1f}, max {s['max']:.1f} ms; " + ", ".join(f"{k}: {v}" for k, v in over.items()))

    diffs, scenes = frame_diffs(root, args.frames)
    source = f"{args.frames} CAM_FRONT sweeps"
    if len(diffs) < 100:
        print(f"only {len(diffs)} consecutive frame pairs in {args.frames} sweeps on disk; using {args.bag}")
        diffs, scenes = frame_diffs_bag(Path(args.bag))
        source = args.bag
    s = summary(diffs, "grey levels")
    res["frame_diff"] = {**s, "frames_per_scene": scenes, "source": source}
    print(f"frame-to-frame change ({source}: {len(scenes)} scenes, {s['n']:,} consecutive pairs of real frames): min {s['min']:.3f}, "
          f"p0.1 {s['p0.1']:.3f}, p1 {s['p1']:.3f}, median {s['median']:.3f} grey levels (identical image = 0)")
    (out / "stream_timing.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, c, col in ((ax[0], "CAM_FRONT", "#2a6fdb"), (ax[1], "RADAR_FRONT", "#8e5bb5")):
        g = gaps[c]
        hi = min(max(320.0, g.max() + 20), 1500.0)
        a.hist(g, bins=np.arange(0, hi + 5, 5), color=col)
        a.set_yscale("log")
        a.set_xlim(0, hi)
        a.axvline(np.median(g), color="#111", lw=1, label=f"median {np.median(g):.0f} ms")
        a.axvline(g.max(), color="#c0392b", lw=1.5, ls="--", label=f"max {g.max():.0f} ms")
        a.set_title(f"{c}: time between frames ({len(g):,} gaps)", fontsize=10)
        a.set_xlabel("gap [ms]")
        a.set_ylabel("count (log)")
        a.legend(fontsize=8, frameon=False)
    a = ax[2]
    a.hist(diffs, bins=60, color="#3a9a5b")
    a.axvline(diffs.min(), color="#c0392b", lw=1.5, ls="--", label=f"smallest real change {diffs.min():.2f}")
    a.axvline(0, color="#111", lw=3, label="frozen image (same bytes) = 0")
    a.set_title(f"Frame-to-frame change, real drives ({len(diffs):,} pairs)", fontsize=10)
    a.set_xlabel("mean |difference| of block grey [grey levels]")
    a.set_ylabel("count")
    a.legend(fontsize=8, frameon=False)
    fig.suptitle("What the watchdogs and the frozen-image check may assume (nuScenes)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "stream_timing.png", dpi=120)
    print(f"figure: {out / 'stream_timing.png'}")


if __name__ == "__main__":
    main()
