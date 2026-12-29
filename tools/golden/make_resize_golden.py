"""Golden files for the C++ port of Pillow's antialiased bilinear resize (rcf_fusion_trt image_preproc).

The fusion node must resize the original camera image exactly like PIL Image.resize(..., BILINEAR)
(tools/eval/preproc_skew.py: plain bilinear without antialiasing costs -0.48 mAP pt / pedestrian -1.3 pt).
Synthetic RGB images (noise, gradients, hard edges) are resized by Pillow; the C++ test must reproduce
every byte. Includes the deployment ratio (1600x900 -> 800x448 at 1/10 scale: 160x90 -> 80x44),
upscaling, and horizontal-only / vertical-only cases. No dataset content: committed for CI.

Format:
    rcf_golden resize 1 <pillow version>
    case <name> <in_w> <in_h> <out_w> <out_h>
    in <hex bytes, RGB interleaved>
    out <hex bytes>
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import PIL
from PIL import Image

OUT = Path(__file__).resolve().parents[2] / "ros2_ws/src/rcf_fusion_trt/test/golden/resize_synthetic.txt"


def image(rng, w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.empty((h, w, 3), np.float64)
    a[..., 0] = 255 * xx / max(w - 1, 1)                        # horizontal gradient
    a[..., 1] = rng.integers(0, 256, (h, w))                     # noise (worst case for filters)
    a[..., 2] = np.where((xx // 3 + yy // 2) % 2 == 0, 250, 5)   # fine checkerboard: aliasing test
    return np.clip(a, 0, 255).astype(np.uint8)


def main() -> None:
    rng = np.random.default_rng(1229)
    cases = [("deploy_ratio", 160, 90, 80, 44), ("down_odd", 37, 23, 16, 11), ("up", 30, 20, 45, 31),
             ("vertical_only", 64, 36, 64, 18), ("horizontal_only", 50, 40, 25, 40), ("down_3x", 61, 47, 20, 15)]
    lines = [f"rcf_golden resize 1 {PIL.__version__}"]
    for name, w, h, ow, oh in cases:
        a = image(rng, w, h)
        out = np.asarray(Image.fromarray(a, "RGB").resize((ow, oh), Image.BILINEAR))
        lines += [f"case {name} {w} {h} {ow} {oh}", "in " + a.tobytes().hex(), "out " + out.tobytes().hex()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB, Pillow {PIL.__version__}, {len(cases)} cases)")


if __name__ == "__main__":
    main()
