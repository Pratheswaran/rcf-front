#!/usr/bin/env python3
"""Side-by-side video of two CARLA AEB runs with the AEB state overlaid (presentation, Week 14).

Each run is the output of tools/carla/run_scenario_stopped_lead.sh with CHASE=<dir>: the chase-camera frames
(<dir>/*.jpg + index.json with simulation times), the run report <run>.json and its <run>_timeline.json. The two
runs are aligned at the moment the lead vehicle is first within --start-gap metres and shown until 2 s after the
ego car stops or hits it. Under each view: speed, gap, time to collision, AEB state and requested deceleration,
then the outcome from the run report. Nothing is re-simulated: every number comes from the recorded timeline.
Writes an MP4 (H.264, needs imageio + imageio-ffmpeg) and optionally a smaller GIF for the README.
Example (host .venv):
  python tools/demo/carla_aeb_video.py \\
    --run "outputs/carla/video/ttc_only:outputs/carla/video_ttc_only.json:TTC-only staging (before)" \\
    --run "outputs/carla/video/final:outputs/carla/video_final.json:Required decel. + path gate (v1.0)" \\
    --title "Stopped lead vehicle at 60 km/h, CARLA closed loop (object level)" --out outputs/carla/aeb_60kph.mp4 --gif
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, PANEL, TITLE = 640, 360, 112, 40           # per-view size; whole frame 1280 x 512 (multiples of 16)
STATE = {0: ("OFF (< 10 km/h)", (120, 120, 120)), 1: ("STANDBY", (90, 110, 130)), 2: ("WARNING (FCW)", (222, 160, 30)),
         3: ("PARTIAL BRAKE", (230, 110, 20)), 4: ("FULL BRAKE", (200, 40, 40))}


def font(size, bold=False):
    for name in (("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),):
        for d in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu"):
            p = Path(d, name)
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size=size)


class Run:
    def __init__(self, spec, start_gap):
        frames_dir, report, self.label = spec.split(":", 2)
        self.dir = Path(frames_dir)
        self.frames = json.loads((self.dir / "index.json").read_text())
        rep_path = Path(report)
        self.report = json.loads(rep_path.read_text())
        self.tl = json.loads(rep_path.with_name(rep_path.stem + "_timeline.json").read_text())
        if not self.frames or not self.tl:
            raise SystemExit(f"{spec}: no frames or no timeline")
        self.ft = np.array([f["t"] for f in self.frames])
        self.tt = np.array([r["t"] for r in self.tl])
        start = next((r["t"] for r in self.tl if r["gap"] is not None and r["gap"] <= start_gap), self.tl[0]["t"])
        self.start = max(start, self.ft[0])
        stop = next((r["t"] for r in self.tl if r["t"] > self.start and (r["v"] < 0.05 or
                                                                        (r["gap"] is not None and r["gap"] <= 0.05))),
                    self.tl[-1]["t"])
        self.end = min(stop + 2.0, self.ft[-1], self.tt[-1])
        sl = self.report.get("stopped_lead") or {}
        if sl.get("collision"):
            self.outcome = (f"COLLISION at {3.6 * (sl.get('impact_speed_mps') or 0):.0f} km/h", (200, 40, 40))
        else:
            self.outcome = (f"STOPPED {sl.get('final_gap_m', float('nan')):.1f} m short", (40, 150, 70))
        self.stop = stop

    def at(self, t):
        t = min(t, self.end)
        f = self.frames[int(np.argmin(np.abs(self.ft - t)))]
        r = self.tl[int(np.argmin(np.abs(self.tt - t)))]
        return Image.open(self.dir / f["file"]).convert("RGB").resize((W, H)), r, t >= self.stop


def panel(run, row, fonts):
    img = Image.new("RGB", (W, PANEL), (24, 26, 30))
    d = ImageDraw.Draw(img)
    f_lab, f_txt = fonts
    d.text((12, 6), run.label, font=f_lab, fill=(235, 235, 235))
    gap = "-" if row["gap"] is None else ("contact" if row["gap"] <= 0.05 else f"{row['gap']:.1f} m")
    ttc = row.get("ttc")
    ttc = "-" if ttc is None or ttc > 99 else f"{ttc:.1f} s"
    d.text((12, 34), f"speed {max(0.0, 3.6 * row['v']):5.1f} km/h    gap {gap}    TTC {ttc}", font=f_txt, fill=(210, 210, 210))
    name, col = STATE.get(row["state"], ("?", (100, 100, 100)))
    d.rounded_rectangle((12, 64, 250, 100), radius=6, fill=col)
    d.text((22, 71), name, font=f_txt, fill=(255, 255, 255))
    d.text((265, 71), f"brake request {row['a_req']:.1f} m/s²", font=f_txt, fill=(210, 210, 210))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="frames_dir:report.json:label (exactly two)")
    ap.add_argument("--title", default="CARLA closed loop")
    ap.add_argument("--start-gap", type=float, default=50.0, help="align runs when the lead is first this close (m)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", default="outputs/carla/aeb_video.mp4")
    ap.add_argument("--gif", action="store_true", help="also write a half-size GIF next to the MP4")
    ap.add_argument("--gif-step", type=int, default=2, help="GIF keeps every n-th frame (smaller file)")
    a = ap.parse_args()
    if len(a.run) != 2:
        raise SystemExit("give exactly two --run")
    runs = [Run(s, a.start_gap) for s in a.run]
    fonts = (font(17, True), font(15))
    f_out = font(22, True)
    f_title = font(18, True)
    dur = max(r.end - r.start for r in runs)
    n = int(dur * a.fps) + 1
    frames = []
    for k in range(n):
        canvas = Image.new("RGB", (2 * W, TITLE + H + PANEL), (12, 12, 14))
        d = ImageDraw.Draw(canvas)
        d.text((12, 10), f"{a.title}    t = {k / a.fps:4.1f} s", font=f_title, fill=(240, 240, 240))
        for i, r in enumerate(runs):
            view, row, done = r.at(r.start + k / a.fps)
            canvas.paste(view, (i * W, TITLE))
            canvas.paste(panel(r, row, fonts), (i * W, TITLE + H))
            if done:                                       # outcome from the run report, over the view
                text, c = r.outcome
                x0 = i * W + 16
                d.rounded_rectangle((x0, TITLE + 14, x0 + 22 + int(d.textlength(text, font=f_out)), TITLE + 56),
                                    radius=8, fill=(255, 255, 255), outline=c, width=4)
                d.text((x0 + 11, TITLE + 22), text, font=f_out, fill=c)
        d.line((W, TITLE, W, TITLE + H + PANEL), fill=(12, 12, 14), width=4)
        frames.append(canvas)
    frames += [frames[-1]] * (2 * a.fps)                  # hold the outcome for 2 s
    import imageio.v2 as imageio
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out, fps=a.fps, codec="libx264", quality=8, macro_block_size=16) as w:
        for fr in frames:
            w.append_data(np.asarray(fr))
    print(f"written {out}: {len(frames)} frames, {len(frames) / a.fps:.1f} s; "
          + "; ".join(f"{r.label}: {r.outcome[0]}" for r in runs))
    if a.gif:
        g = out.with_suffix(".gif")
        small = [fr.resize((fr.width // 2, fr.height // 2)).quantize(colors=96) for fr in frames[::a.gif_step]]
        small[0].save(g, save_all=True, append_images=small[1:], duration=int(1000 * a.gif_step / a.fps), loop=0,
                      optimize=True)
        print(f"written {g} ({g.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
