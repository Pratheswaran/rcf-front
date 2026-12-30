import numpy as np

from rcf.corruptions import apply
from rcf.monitor import (DEGRADED, Thresholds, FALLBACK_CAMERA, FALLBACK_RADAR, NOMINAL, UNAVAILABLE, ModeStateMachine,
                         assess, model_for_mode)


def _scene(rng=np.random.default_rng(0)):
    # textured synthetic image: smooth gradient + edges + noise
    yy, xx = np.mgrid[0:448, 0:800]
    grey = 60 + 0.15 * xx + 40 * ((xx // 40 + yy // 40) % 2) + rng.normal(0, 8, (448, 800))
    img = np.clip(np.stack([grey, grey * 0.9, grey * 0.8]), 0, 255).astype(np.uint8)
    return {"image": img, "ego_from_cam": np.eye(4, dtype=np.float32),
            "radar": rng.normal(size=(50, 8)).astype(np.float32)}


def test_clean_frame_is_nominal():
    assert assess(_scene())["mode"] == NOMINAL


def test_total_losses_select_fallbacks():
    s = _scene()
    assert assess(apply(s, "cam_frame_loss", 1, np.random.default_rng(0)))["mode"] == FALLBACK_RADAR
    assert assess(apply(s, "rad_loss", 1, np.random.default_rng(0)))["mode"] == FALLBACK_CAMERA
    both = apply(apply(s, "cam_frame_loss", 1, np.random.default_rng(0)), "rad_loss", 1, np.random.default_rng(0))
    assert assess(both)["mode"] == UNAVAILABLE


def test_partial_degradation_flags_but_keeps_fusion():
    h = assess(apply(_scene(), "cam_blockage", 5, np.random.default_rng(1)), Thresholds(cam_featureless_frac=0.2))
    assert h["mode"] == DEGRADED and "cam_featureless" in h["reasons"]
    assert model_for_mode(h["mode"]) == "fusion"
    h = assess(apply(_scene(), "cam_blur", 5, np.random.default_rng(1)))
    assert h["mode"] == DEGRADED and "cam_blur" in h["reasons"]


def test_state_machine_debounce_and_hysteresis():
    ok = {"mode": NOMINAL, "camera_lost": False, "radar_lost": False}
    lost = {"mode": FALLBACK_RADAR, "camera_lost": True, "radar_lost": False}
    sm = ModeStateMachine(enter_frames=2, exit_frames=3)
    seq = [ok, lost, lost, lost, ok, ok, ok, ok]
    modes = [sm.step(f) for f in seq]
    assert modes == [NOMINAL, NOMINAL, FALLBACK_RADAR, FALLBACK_RADAR, FALLBACK_RADAR, FALLBACK_RADAR,
                     NOMINAL, NOMINAL]
    # a single lost frame (e.g. one dropped message) does not trigger a fallback
    sm = ModeStateMachine(enter_frames=2)
    assert [sm.step(f) for f in [ok, lost, ok]] == [NOMINAL, NOMINAL, NOMINAL]


def test_thresholds_load_from_file(tmp_path):
    import json
    from rcf.monitor import load_thresholds
    assert load_thresholds(tmp_path / "missing.json") == Thresholds()
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"source": "x", "cam_sharpness": 42.0}))
    t = load_thresholds(f)
    assert t.cam_sharpness == 42.0 and t.cam_dark_frac == Thresholds().cam_dark_frac


def test_frame_change_detects_frozen_image():
    from rcf.monitor import FrameChange
    s = _scene()
    fc = FrameChange()
    assert fc.update(s["image"]) == float("inf")                   # first frame: nothing to compare
    assert fc.update(s["image"]) == 0.0                            # same image again: frozen
    moved = np.roll(s["image"], 8, axis=2)                         # scene moved by 8 px
    assert fc.update(moved) > 1.0
    fc.reset()
    assert fc.update(moved) == float("inf")
    frozen = assess({**s, "frozen": True})
    assert frozen["camera_lost"] and frozen["mode"] == FALLBACK_RADAR and frozen["reasons"] == []


def test_stream_watchdog_enters_fallback_at_once():
    ok = {"mode": NOMINAL, "camera_lost": False, "radar_lost": False}
    sm = ModeStateMachine(enter_frames=2, exit_frames=3)
    assert sm.step(ok) == NOMINAL
    # one watchdog step is enough: the stream timeout already is the persistence check
    assert sm.step({"mode": FALLBACK_RADAR, "camera_lost": True, "radar_lost": False}, camera_stream_lost=True) == FALLBACK_RADAR
    assert [sm.step(ok) for _ in range(3)] == [FALLBACK_RADAR, FALLBACK_RADAR, NOMINAL]
    assert sm.step(ok, radar_stream_lost=True) == FALLBACK_CAMERA
    assert assess({**_scene(), "radar_stream_lost": True})["mode"] == FALLBACK_CAMERA
