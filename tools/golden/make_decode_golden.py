"""Write golden files for the C++ port of the CenterPoint decoder (rcf_fusion_trt, ADR-0007).

Synthetic heatmaps (random logits with planted peaks, including adjacent peaks, border peaks and
plateau-free values) and random regression maps on small grids, decoded by the Python reference
rcf.models.centerpoint_head.decode. The C++ test must reproduce every detection within 1e-4.
No dataset content: committed for CI. (Real-frame decoding is checked by trt_parity on the local
nuScenes golden frames.)

Plain-text format:
    rcf_golden decode 1
    case <name> <C> <NX> <NY> <x_min> <y_min> <cell> <top_k> <score_threshold>
    hm <C*NX*NY logits>
    reg <10*NX*NY values>
    expect <K>
    <x y z w l h yaw vx vy score label>     (K lines, in the reference order)

Equal scores are common with an FP16 engine (logits on the FP16 grid), and torch.topk orders ties
arbitrarily, so the C++ test compares after sorting both lists by (score desc, label, x, y).

Example:
    python tools/golden/make_decode_golden.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

import torch  # noqa: E402

from rcf.models.bev import BevGrid  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "ros2_ws/src/rcf_fusion_trt/test/golden/decode_synthetic.txt"


def case(lines, name, rng, c, nx, ny, top_k, thr, n_peaks, fp16=False):
    grid = BevGrid(x_min=0.0, x_max=nx * 0.4, y_min=-ny * 0.2, y_max=ny * 0.2, cell=0.4)
    hm = rng.normal(-5.0, 1.0, (c, nx, ny))
    for _ in range(n_peaks):                         # planted objects: a peak with a falling neighbourhood
        k, ix, iy = rng.integers(c), rng.integers(nx), rng.integers(ny)
        h = float(rng.choice([0.5, 1.5, 3.0])) if fp16 else rng.uniform(-2.0, 8.0)  # fp16: equal peak heights
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                jx, jy = ix + dx, iy + dy
                if 0 <= jx < nx and 0 <= jy < ny:
                    hm[k, jx, jy] = max(hm[k, jx, jy], h - (1.0 + rng.uniform()) * (abs(dx) + abs(dy)))
    reg = rng.normal(0.0, 0.5, (10, nx, ny))
    reg[3:6] = rng.uniform(-1.0, 5.0, (3, nx, ny))   # includes log sizes above the 4.0 clamp
    hm, reg = hm.astype(np.float32), reg.astype(np.float32)
    if fp16:  # the FP16 engine outputs logits on the FP16 grid: many detections share the exact same score
        hm = hm.astype(np.float16).astype(np.float32)
    det = decode(torch.from_numpy(hm)[None], torch.from_numpy(reg)[None], grid, top_k=top_k,
                 score_threshold=thr)[0]
    lines.append(f"case {name} {c} {nx} {ny} {grid.x_min:.9g} {grid.y_min:.9g} {grid.cell:.9g} {top_k} {thr:.9g}")
    lines.append("hm " + " ".join(f"{v:.9g}" for v in hm.ravel()))
    lines.append("reg " + " ".join(f"{v:.9g}" for v in reg.ravel()))
    lines.append(f"expect {len(det)}")
    lines += [" ".join(f"{v:.9g}" for v in d[:10]) + f" {int(d[10])}" for d in det]
    return len(det)


def main() -> None:
    rng = np.random.default_rng(20261229)
    lines = ["rcf_golden decode 1"]
    counts = [case(lines, "dense", rng, 4, 16, 16, 100, 0.05, 40),
              case(lines, "topk_limit", rng, 4, 16, 16, 5, 0.05, 40),
              case(lines, "high_threshold", rng, 2, 12, 20, 100, 0.5, 25),
              case(lines, "rectangular", rng, 3, 20, 8, 50, 0.05, 30),
              case(lines, "fp16_ties", rng, 4, 16, 16, 100, 0.05, 60, fp16=True)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB): detections per case {counts}")


if __name__ == "__main__":
    main()
