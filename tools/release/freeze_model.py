"""Freeze a trained checkpoint for deployment: immutable copy + manifest with hash, metrics and provenance.

The manifest (committed to docs/06_model/) is what every later stage refers to: the ONNX export, the
TensorRT engine and the C++ node must name the same SHA-256, so a result can always be traced back to
the exact weights, training command and code version that produced it.

Example (inside the dev container):
    python tools/release/freeze_model.py --checkpoint checkpoints/fusion_robust_ft/best.pt --version v0.2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo: Path) -> str:
    try:
        return subprocess.run(["git", "-c", f"safe.directory={repo}", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default="checkpoints/fusion_robust_ft/best.pt")
    ap.add_argument("--version", default="v0.2")
    ap.add_argument("--name", default="rcf_fusion")
    ap.add_argument("--extra", nargs="*", default=["perception/rcf/uncertainty/conformal_runD.json",
                                                    "perception/rcf/monitor/thresholds.json"],
                    help="configuration files that belong to this model (hashed into the manifest)")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    src = Path(args.checkpoint)
    if not src.exists():
        raise SystemExit(f"{src} not found")

    import torch
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    n_params = sum(v.numel() for k, v in ckpt["model"].items()
                   if hasattr(v, "numel") and v.is_floating_point() and "running_" not in k)

    frozen_dir = repo / "checkpoints" / "frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    dst = frozen_dir / f"{args.name}_{args.version}.pt"
    if dst.exists() and sha256(dst) != sha256(src):
        raise SystemExit(f"{dst} already exists with different weights: a frozen model is never overwritten")
    shutil.copy2(src, dst)
    dst.chmod(0o444)   # read-only

    report_file = src.parent / "report.json"
    manifest = {
        "name": args.name, "version": args.version,
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file": str(dst.relative_to(repo)), "sha256": sha256(dst), "bytes": dst.stat().st_size,
        "parameters": int(n_params), "source_checkpoint": str(src), "epoch": ckpt.get("epoch"),
        "validation": ckpt.get("val", {}).get("mAP"), "training_args": ckpt.get("args", {}),
        "training_report": json.loads(report_file.read_text()) if report_file.exists() else None,
        "code_commit": git_commit(repo),
        "configuration": {p: sha256(repo / p) for p in args.extra if (repo / p).exists()},
    }
    out = repo / "docs" / "06_model" / f"frozen_model_{args.version}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, default=str))
    print(f"Frozen {src} -> {dst} (read-only)")
    print(f"  sha256 {manifest['sha256']}")
    print(f"  {n_params / 1e6:.2f} M parameters, epoch {manifest['epoch']}, val mAP {manifest['validation']}")
    print(f"  code commit {manifest['code_commit']}")
    print(f"Manifest: {out.relative_to(repo)}")


if __name__ == "__main__":
    main()
