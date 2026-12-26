import numpy as np
import pytest

from rcf.corruptions import CORRUPTIONS, apply


def _sample(rng=np.random.default_rng(0)):
    return {"image": rng.integers(0, 255, (3, 64, 112), dtype=np.uint8),
            "ego_from_cam": np.eye(4, dtype=np.float32),
            "radar": np.column_stack([rng.uniform(2, 50, 100), rng.uniform(-20, 20, (100, 1)).ravel(),
                                      np.zeros((100, 6))]).astype(np.float32)}


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_shapes_dtypes_and_input_untouched(name):
    s = _sample()
    before = {k: v.copy() for k, v in s.items()}
    out = apply(s, name, 3, np.random.default_rng(1))
    assert out["image"].shape == s["image"].shape and out["image"].dtype == np.uint8
    assert out["radar"].shape[1] == 8 and out["radar"].dtype == np.float32
    assert out["ego_from_cam"].shape == (4, 4)
    for k in before:
        assert np.array_equal(before[k], s[k])   # the original sample is never modified


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_deterministic_with_seed(name):
    s = _sample()
    a, b = apply(s, name, 4, np.random.default_rng(5)), apply(s, name, 4, np.random.default_rng(5))
    for k in ("image", "radar", "ego_from_cam"):
        assert np.array_equal(a[k], b[k])


def test_each_corruption_changes_only_its_sensor():
    s = _sample()
    for name, c in CORRUPTIONS.items():
        out = apply(s, name, 3, np.random.default_rng(2))
        cam_changed = not (np.array_equal(out["image"], s["image"])
                           and np.array_equal(out["ego_from_cam"], s["ego_from_cam"]))
        radar_changed = not np.array_equal(out["radar"], s["radar"])
        assert cam_changed == (c.sensor == "camera"), name
        assert radar_changed == (c.sensor == "radar"), name


def test_severity_ordering():
    s = _sample()
    kept = [len(apply(s, "rad_dropout", k, np.random.default_rng(3))["radar"]) for k in range(1, 6)]
    assert kept == sorted(kept, reverse=True)
    added = [len(apply(s, "rad_clutter", k, np.random.default_rng(3))["radar"]) for k in range(1, 6)]
    assert added == sorted(added)
    assert len(apply(s, "rad_loss", 1, np.random.default_rng(0))["radar"]) == 0
    assert apply(s, "cam_frame_loss", 1, np.random.default_rng(0))["image"].max() == 0


def test_misalignment_preserves_range_from_mount():
    s = _sample()
    out = apply(s, "rad_misalign", 5, np.random.default_rng(0))["radar"]
    m = np.array([3.4, 0.0])
    assert np.allclose(np.linalg.norm(out[:, :2] - m, axis=1), np.linalg.norm(s["radar"][:, :2] - m, axis=1),
                       atol=1e-4)


def test_radar_only_sample_ignores_camera_corruption():
    s = _sample()
    del s["image"]
    out = apply(s, "cam_blur", 3, np.random.default_rng(0))
    assert "image" not in out
