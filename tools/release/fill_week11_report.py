"""Fill the Week 11 verification report from the result files and copy its figures and data into the docs.

The report text (docs/04_verification/reports/week11_safety_monitor.rst) carries @@TOKENS@@ where numbers go,
so every number in it comes from a result file of the replays, not from typing:

    outputs/replay/monitor_check.{json,png}                      healthy drive (run_monitor_replay.sh)
    outputs/replay/faults/<scene>_fault_campaign.{json,png}      fault campaign (run_fault_campaign.sh)
    outputs/replay/faults/<scene>_cam_dropout.png                detail figure
    outputs/eval/stream_timing/stream_timing.{json,png}          gap study (stream_timing_study.py)
    outputs/aeb_monitor/{summary,window}.json, <scene>_aeb_monitor.png   AEB study (run_aeb_monitor_study.sh)

Fails if a file is missing or a token stays unfilled. Run once, before committing the report.

Example (host or container):
    python3 tools/release/fill_week11_report.py
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/04_verification/reports/week11_safety_monitor.rst"
FIG = ROOT / "docs/04_verification/reports/figures"
DATA = ROOT / "docs/04_verification/reports/data"
FAULT_SCENE, AEB_SCENE = "scene-0061", "scene-0003"
LABEL = {"cam_black": "Black frames", "cam_blockage": "50 % blockage", "cam_blur": "Heavy blur",
         "cam_glare": "Low-sun glare", "cam_dropout": "Camera stream stops", "cam_frozen": "Frozen image",
         "radar_loss": "Radar stream stops"}
AEB_LABEL = {"clean": "No fault", "cam_glare": "Low-sun glare", "cam_blur": "Heavy blur", "radar_loss": "Radar stream stops"}


def load(rel: str) -> dict:
    p = ROOT / rel
    if not p.exists():
        sys.exit(f"missing result file {rel}")
    return json.loads(p.read_text())


def table(header: list, rows: list) -> str:
    out = [".. list-table::", "   :header-rows: 1", ""]
    for r in [header] + rows:
        out.append("   * - " + str(r[0]))
        out += ["     - " + str(c) for c in r[1:]]
    return "\n".join(out)


def ms(x) -> str:
    return f"{x:.0f} ms" if x is not None else "-"


def main() -> None:
    clean = load("outputs/replay/monitor_check.json")
    faults = load(f"outputs/replay/faults/{FAULT_SCENE}_fault_campaign.json")
    timing = load("outputs/eval/stream_timing/stream_timing.json")
    aeb = load("outputs/aeb_monitor/summary.json")

    tok = {}
    tok["CLEAN_FRAMES"] = str(clean["frames"])
    tok["CLEAN_ERR"] = f"{max(clean['worst_rel_error'].values()):.1e}"
    tok["CLEAN_FA"] = str(clean["false_alarms"])
    tok["CLEAN_MS_MED"] = f"{clean['ms_median']:.1f}"
    tok["CLEAN_MS_P99"] = f"{clean['ms_p99']:.1f}"
    tok["CLEAN_STARTUP"] = str(sum(r["node_mode"] != "NOMINAL" for r in clean["series"] if r["t"] < 1.0))
    if not clean["pass"]:
        sys.exit("the healthy-drive check did not pass")

    by = {r["case"]: r for r in faults}
    tok["FAULT_MET"] = str(sum(r["latency_met"] for r in faults))
    for c in LABEL:
        r = by[c]
        tok[f"LAT_{c}"] = ms(r["latency_ms"]) if r["detected"] else "not detected"
    rows = [[LABEL[c], by[c]["mode"] or "not detected", ms(by[c]["latency_ms"]) if by[c]["detected"] else "-",
             "met" if by[c]["latency_met"] else ("**missed**" if by[c]["detected"] else "**not detected**"),
             ms(by[c]["recovery_ms"]), by[c]["false_alarms"], "yes" if by[c]["equivalent"] else "**no**"] for c in LABEL]
    tok["FAULT_TABLE"] = table(["Fault", "Detected as", "Latency", "300 ms", "Back to NOMINAL after the fault",
                                "False alarms before the fault", "C++ = Python"], rows)

    cam, rad, diff = timing["CAM_FRONT"], timing["RADAR_FRONT"], timing["frame_diff"]
    tok["CAM_N"], tok["RAD_N"] = f"{cam['n']:,}", f"{rad['n']:,}"
    tok["CAM_MAX"], tok["RAD_MAX"] = f"{cam['max']:.0f}", f"{rad['max']:.0f}"
    tok["DIFF_MIN"] = f"{diff['min']:.2f}"
    tok["TIMING_TABLE"] = table(
        ["Quantity", "Samples", "Median", "99.9 %", "Extreme", "Above 200 ms", "Above 250 ms"],
        [["Camera gap (CAM_FRONT)", f"{cam['n']:,}", f"{cam['median']:.0f} ms", f"{cam['p99.9']:.0f} ms",
          f"max {cam['max']:.0f} ms", cam["count_over"][">200 ms"], cam["count_over"][">250 ms"]],
         ["Radar gap (RADAR_FRONT)", f"{rad['n']:,}", f"{rad['median']:.0f} ms", f"{rad['p99.9']:.0f} ms",
          f"max {rad['max']:.0f} ms", rad["count_over"][">200 ms"], rad["count_over"][">250 ms"]],
         ["Frame-to-frame change (grey levels)", f"{diff['n']:,} pairs, {len(diff['frames_per_scene'])} drives",
          f"{diff['median']:.2f}", f"0.1 %: {diff['p0.1']:.2f}", f"min {diff['min']:.2f}", "-", "-"]])

    w = aeb["window"]
    tok["AEB_WINDOW"] = f"{w['start_s']:.1f}-{w['start_s'] + w['duration_s']:.1f} s after the first message"
    arows = aeb["rows"]
    tok["AEB_EQ"] = f"{sum(r['equivalent'] for r in arows)}/{len(arows)}"
    tok["AEB_OFF_NOWARN"] = str(sum(r["monitor"] == "off" and r["case"] != "clean" and r["brakes"] > 0 and r["fcw"] == 0
                                    for r in arows))
    if not aeb["rule_ok"]:
        sys.exit("the AEB study reports a braking entered while degraded")
    tok["AEB_TABLE"] = table(
        ["Case", "Monitor", "Warnings", "Brakings", "Frames degraded", "Brakings entered while degraded", "C++ = Python"],
        [[AEB_LABEL[r["case"]], r["monitor"], r["fcw"], r["brakes"], f"{r['degraded_frames']}/{r['frames']}",
          r["brakes_entered_degraded"], "yes" if r["equivalent"] else "**no**"] for r in arows])

    text = REPORT.read_text()
    for k, v in tok.items():
        text = text.replace(f"@@{k}@@", v)
    left = sorted(set(re.findall(r"@@(\w+)@@", text)))
    if left:
        sys.exit(f"unfilled tokens: {left}")
    REPORT.write_text(text)

    FIG.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    for src, dst in [("outputs/replay/monitor_check.png", "monitor_clean_week11.png"),
                     (f"outputs/replay/faults/{FAULT_SCENE}_fault_campaign.png", "fault_campaign_week11.png"),
                     (f"outputs/replay/faults/{FAULT_SCENE}_cam_dropout.png", "fault_camera_stream_stop_week11.png"),
                     ("outputs/eval/stream_timing/stream_timing.png", "stream_timing_week11.png"),
                     (f"outputs/aeb_monitor/{AEB_SCENE}_aeb_monitor.png", "aeb_monitor_week11.png")]:
        if not (ROOT / src).exists():
            sys.exit(f"missing figure {src}")
        shutil.copyfile(ROOT / src, FIG / dst)
    small = {k: v for k, v in clean.items() if k not in ("series", "bar")}
    (DATA / "monitor_clean_week11.json").write_text(json.dumps(small, indent=1))
    (DATA / "fault_campaign_week11.json").write_text(json.dumps(faults, indent=1))
    (DATA / "stream_timing_week11.json").write_text(json.dumps(timing, indent=1))
    (DATA / "aeb_monitor_week11.json").write_text(json.dumps(aeb, indent=1))
    print(f"filled {len(tok)} tokens in {REPORT.relative_to(ROOT)}; copied 5 figures and 4 data files")
    print(f"faults met: {tok['FAULT_MET']}/7; healthy drive: {tok['CLEAN_FRAMES']} frames, {tok['CLEAN_FA']} false alarms, "
          f"{tok['CLEAN_MS_MED']} ms median; AEB: brake without warning (monitor off) {tok['AEB_OFF_NOWARN']}/3, C++ = Python {tok['AEB_EQ']}")


if __name__ == "__main__":
    main()
