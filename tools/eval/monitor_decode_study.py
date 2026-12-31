#!/usr/bin/env python3
"""Can the safety monitor decode the camera at half size? (Step 75a, monitor speed fix)

The node today decodes the full 1600x900 JPEG and resizes it (Pillow-exact, antialiased) to 800x448 (A). Candidate
B: libjpeg's scaled decode at 1/2 (800x450, Pillow: Image.draft) and the same resize to 800x448. B is not the
same image, so before using it:
  1. bit-exactness of the C++ decoders against Pillow on real images (hash file from monitor_bench), for A and B
  2. how much every camera metric moves between A and B, and whether any per-frame decision changes
     (frame mode and degradation reasons with the calibrated thresholds), on a spread sample of real keyframes
Writes outputs/eval/monitor_decode_study.json.
Example (dev container, after monitor_bench wrote the hash file):
  python tools/eval/monitor_decode_study.py --hashes outputs/eval/monitor_bench_hash.csv
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from rcf.monitor import assess, load_thresholds

KEYS = ("std", "mean", "dark_frac", "saturated_frac", "featureless_frac", "sharpness")


def fnv1a(b: bytes) -> int:
    h = 1469598103934665603
    for c in b:
        h = ((h ^ c) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def image(path: Path, half: bool) -> np.ndarray:
    im = Image.open(path)
    if half:
        im.draft("RGB", (im.width // 2, im.height // 2))
    return np.ascontiguousarray(np.asarray(im.convert("RGB").resize((800, 448), Image.BILINEAR)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/datasets/nuscenes/samples/CAM_FRONT")
    ap.add_argument("--hashes", default=None, help="CSV from monitor_bench (file, sizeA, hashA, sizeB, hashB)")
    ap.add_argument("--sample", type=int, default=3000, help="keyframes spread over the sorted list")
    ap.add_argument("--out", default="outputs/eval/monitor_decode_study.json")
    a = ap.parse_args()
    d = Path(a.dir)
    res = {}
    if a.hashes:
        rows = list(csv.reader(open(a.hashes)))
        same = {"A": 0, "B": 0}
        for r in rows:
            p = d / r[0]
            same["A"] += fnv1a(image(p, False).tobytes()) == int(r[2])
            same["B"] += fnv1a(image(p, True).tobytes()) == int(r[4])
        res["bit_exact"] = {"files": len(rows), **same}
        print(f"C++ vs Pillow, bit-identical 800x448 images: A {same['A']}/{len(rows)}, B {same['B']}/{len(rows)}")
    files = sorted(d.glob("*.jpg"))
    pick = files[:: max(1, len(files) // a.sample)][: a.sample]
    thr = load_thresholds()
    rel = {k: [] for k in KEYS}
    modes, reasons_a, reasons_b, flips = Counter(), Counter(), Counter(), []
    for p in pick:
        ia, ib = image(p, False).transpose(2, 0, 1), image(p, True).transpose(2, 0, 1)
        ra = assess({"image": ia, "radar": np.zeros((50, 1))}, thr)
        rb = assess({"image": ib, "radar": np.zeros((50, 1))}, thr)
        for k in KEYS:
            x, y = ra["camera"][k], rb["camera"][k]
            rel[k].append(abs(y - x) / max(abs(x), 1e-6) if k in ("std", "mean", "sharpness") else abs(y - x))
        modes[(ra["mode"], rb["mode"])] += 1
        reasons_a.update(ra["reasons"]); reasons_b.update(rb["reasons"])
        if ra["mode"] != rb["mode"] or sorted(ra["reasons"]) != sorted(rb["reasons"]):
            flips.append({"file": p.name, "A": [ra["mode"], ra["reasons"]], "B": [rb["mode"], rb["reasons"]],
                          "sharpness": [round(ra["camera"]["sharpness"], 1), round(rb["camera"]["sharpness"], 1)]})
    res["frames"] = len(pick)
    res["metric_change"] = {k: {"median": float(np.median(v)), "p99": float(np.percentile(v, 99)), "max": float(np.max(v))}
                            for k, v in rel.items()}
    res["mode_pairs"] = {f"{x}->{y}": c for (x, y), c in modes.items()}
    res["reasons_A"], res["reasons_B"] = dict(reasons_a), dict(reasons_b)
    res["decision_changes"] = flips
    print(f"{len(pick)} keyframes; metric change B vs A (relative for std/mean/sharpness, absolute for fractions):")
    for k, v in res["metric_change"].items():
        print(f"  {k:<17} median {v['median']:.4f}  p99 {v['p99']:.4f}  max {v['max']:.4f}")
    print(f"frame mode A->B: {res['mode_pairs']}")
    print(f"reasons A {dict(reasons_a)} | B {dict(reasons_b)}; frames with a changed decision: {len(flips)}")
    for f in flips[:8]:
        print(f"  {f}")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
