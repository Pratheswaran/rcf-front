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


def test_temporal_blockage_detects_covered_lens_and_holds_at_standstill():
    from rcf.monitor import TemporalBlockage, block_sums, stuck_share
    rng = np.random.default_rng(3)
    base = _scene()["image"]
    tb = TemporalBlockage(Thresholds())
    t, dt = 0.0, 1 / 12
    for i in range(24):                                   # clean drive: the scene moves 6 px per frame
        assert tb.update(t, np.roll(base, 6 * i, axis=2), speed=10.0) is False
        t += dt
    assert tb.share == 0.0
    mask = np.zeros((448, 800), bool)
    mask[:, :400] = True                                  # left half covered by mud (grey 55 + sensor noise)
    first = None
    for i in range(24, 60):
        img = np.roll(base, 6 * i, axis=2).astype(np.float32)
        img[:, mask] = 55 + rng.normal(0, 2, (3, int(mask.sum())))
        if tb.update(t, np.clip(img, 0, 255).astype(np.uint8), speed=10.0) and first is None:
            first = t - 24 * dt
        t += dt
    assert first is not None and 1.0 <= first <= 1.75     # needs the 1 s lag + 0.5 s persistence
    assert 0.45 <= tb.share <= 0.55
    assert tb.update(t, np.roll(base, 0, axis=2), speed=0.0) is True       # standstill: state held
    assert assess({**_scene(), "blocked": True})["reasons"] == ["cam_blocked"]
    assert assess({**_scene(), "blocked": True})["mode"] == DEGRADED
    s = block_sums(base)
    assert stuck_share(s, s, Thresholds()) == 1.0         # identical textured frames: every tile stuck
    white = block_sums(np.full((3, 448, 800), 255, np.uint8))
    assert stuck_share(white, white, Thresholds()) == 0.0  # clipped white cannot show change: not counted


def test_odd_speed_limit_with_hysteresis_and_unavailable_mode():
    from rcf.monitor import OddCheck
    odd = OddCheck(Thresholds())
    seq = [10.0, 19.4, 19.5, 19.0, 18.9, 18.8, 19.5]          # 70 km/h = 19.44 m/s, released below 18.89
    assert [odd.update(v) for v in seq] == [False, False, True, True, True, False, True]
    ok = {"mode": NOMINAL, "camera_lost": False, "radar_lost": False}
    sm = ModeStateMachine(enter_frames=2, exit_frames=3)
    assert sm.step(ok) == NOMINAL
    assert sm.step(ok, unavailable=True) == UNAVAILABLE        # at once, no debounce
    assert sm.step(ok, unavailable=True) == UNAVAILABLE
    assert [sm.step(ok) for _ in range(3)] == [UNAVAILABLE, UNAVAILABLE, NOMINAL]   # recovery after 3 healthy frames


def test_ego_inconsistency_degrades_and_keeps_fallbacks():
    s = _scene()
    h = assess({**s, "ego_inconsistent": True})
    assert h["mode"] == DEGRADED and "ego_inconsistent" in h["reasons"]
    lost = apply(s, "cam_frame_loss", 1, np.random.default_rng(0))
    h = assess({**lost, "ego_inconsistent": True})
    assert h["mode"] == FALLBACK_RADAR and "ego_inconsistent" in h["reasons"]
