"""Tests for the fusion model, radar depth prior, flip augmentation and repeat-factor sampling."""
import numpy as np
import pytest
import torch
from pyquaternion import Quaternion

from rcf.models.camera_lss import STRIDE, depth_bins
from rcf.models.fusion import FusionBEV, radar_depth_prior
from rcf.train.augment import flip_inputs, repeat_factors

W, H = 800, 448
K = np.array([[560.0, 0, 405.0], [0, 560.0, 230.0], [0, 0, 1]], np.float32)


def _mount(yaw_deg=2.0):
    R0 = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], np.float64)            # cam z fwd -> ego x
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = Quaternion(axis=[0, 0, 1], degrees=yaw_deg).rotation_matrix @ R0
    T[:3, 3] = [1.5, 0.1, 1.5]
    return T


def _project(p_ego, K, ego_from_cam):
    cam = np.linalg.inv(ego_from_cam) @ np.append(p_ego, 1.0)
    return K[0, 0] * cam[0] / cam[2] + K[0, 2], K[1, 1] * cam[1] / cam[2] + K[1, 2]


def test_flip_keeps_camera_geometry_consistent():
    T = _mount()
    p = np.array([20.0, 3.0, 0.5])
    u, v = _project(p, K, T)
    radar = np.zeros((1, 8), np.float32)
    boxes = np.array([[20.0, 3.0, 0.5, 2, 4, 1.5, 0.3, 1.0, 0.5]], np.float32)
    img = np.zeros((3, H, W), np.uint8)
    _, b2, _, K2, T2, uv2 = flip_inputs(radar, boxes, img, K, T, np.array([[u, v]], np.float32))
    u2, v2 = _project(np.array([20.0, -3.0, 0.5]), K2, T2)
    assert u2 == pytest.approx((W - 1) - u, abs=1e-3) and v2 == pytest.approx(v, abs=1e-3)
    assert uv2[0, 0] == pytest.approx((W - 1) - u) and b2[0, 1] == -3.0 and b2[0, 6] == pytest.approx(-0.3)
    assert np.linalg.det(T2[:3, :3]) == pytest.approx(1.0, abs=1e-5)       # still a proper rotation


def test_radar_prior_marks_the_right_bin_and_column():
    T = _mount(0.0)
    p = np.array([21.5, 0.1, 1.5], np.float32)                              # 20 m in front of the camera
    u, v = _project(p.astype(np.float64), K, T)
    pts = torch.zeros(1, 1, 8)
    pts[0, 0, :3] = torch.from_numpy(p)
    prior = radar_depth_prior(pts, torch.ones(1, 1, dtype=torch.bool), torch.from_numpy(K)[None],
                              torch.from_numpy(T)[None])
    D = len(depth_bins())
    assert prior.shape == (1, D + 1, H // STRIDE, W // STRIDE)
    col, row = int(u // STRIDE), int(v // STRIDE)
    assert prior[0, 19, row, col] == 1.0 and prior[0, :D].sum() == 5.0      # bin 19 = 20-21 m, 5 rows
    assert prior[0, D, row, col] > 0


def test_fusion_forward_backward_small():
    model = FusionBEV(pretrained=False, image_size=(64, 128))
    img = torch.randint(0, 255, (2, 3, 64, 128), dtype=torch.uint8)
    Kt = torch.tensor([[100.0, 0, 64], [0, 100.0, 32], [0, 0, 1]]).expand(2, 3, 3)
    Tt = torch.from_numpy(_mount(0.0)).expand(2, 4, 4)
    pts = torch.rand(2, 30, 8) * 20
    hm, reg, dl = model(img, Kt, Tt, pts, torch.ones(2, 30, dtype=torch.bool))
    assert hm.shape == (2, 4, 128, 128) and dl.shape[1] == len(depth_bins())
    (hm.mean() + reg.mean() + dl.mean()).backward()
    assert model.radar.mlp[0].weight.grad is not None


def test_repeat_factors_favour_rare_classes():
    sets = {f"car{i}": [0] for i in range(90)}
    sets.update({f"bike{i}": [0, 3] for i in range(10)})
    r = repeat_factors(sets, 4, threshold=0.3)
    assert r["car0"] == 1.0 and r["bike0"] == pytest.approx(np.sqrt(0.3 / 0.1))


def test_gated_fusion_forward_backward_and_gate_map():
    model = FusionBEV(pretrained=False, image_size=(64, 128), gate=True)
    img = torch.randint(0, 255, (2, 3, 64, 128), dtype=torch.uint8)
    Kt = torch.tensor([[100.0, 0, 64], [0, 100.0, 32], [0, 0, 1]]).expand(2, 3, 3)
    Tt = torch.from_numpy(_mount(0.0)).expand(2, 4, 4)
    pts = torch.rand(2, 30, 8) * 20
    hm, reg, dl = model(img, Kt, Tt, pts, torch.ones(2, 30, dtype=torch.bool))
    assert model.last_gate.shape == (2, 2, 128, 128)
    assert torch.allclose(model.last_gate, torch.full_like(model.last_gate, torch.sigmoid(torch.tensor(2.0))))
    (hm.mean() + reg.mean() + dl.mean()).backward()
    assert model.gate[-1].weight.grad is not None


def test_robust_augment_drops_one_sensor_and_masks_depth():
    import numpy as np
    from rcf.train.augment import robust_augment
    s = {"image": np.full((3, 8, 16), 100, np.uint8), "ego_from_cam": np.eye(4, dtype=np.float32),
         "radar": np.ones((10, 8), np.float32), "depth_target": np.zeros((2, 4), np.int64)}
    cam = robust_augment(s, np.random.default_rng(0), cam_drop=1.0)
    assert cam["image"].max() == 0 and (cam["depth_target"] == -1).all() and len(cam["radar"]) == 10
    rad = robust_augment(s, np.random.default_rng(0), radar_drop=1.0)
    assert len(rad["radar"]) == 0 and rad["image"].max() == 100
    same = robust_augment(s, np.random.default_rng(0))
    assert same is s
    hits = sum(robust_augment(s, np.random.default_rng(i), corrupt=1.0) is not s for i in range(20))
    assert hits == 20


def test_depth_loss_is_zero_when_no_target():
    from rcf.models.camera_lss import depth_loss
    logits = torch.randn(2, len(depth_bins()), 4, 8, requires_grad=True)
    loss = depth_loss(logits, torch.full((2, 4, 8), -1, dtype=torch.long))
    assert loss.item() == 0.0
    loss.backward()
