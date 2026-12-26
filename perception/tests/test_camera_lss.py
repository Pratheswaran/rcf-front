"""Tests for the camera-only LSS baseline: geometry, splatting, depth targets, forward pass, dataset inputs."""
import io

import numpy as np
import torch
from PIL import Image

from rcf.data import sample_cache as sc
from rcf.models.bev import BevGrid
from rcf.models.camera_lss import STRIDE, CameraLSS, depth_bins, depth_loss, depth_target
from rcf.train.cache_dataset import CacheDataset, collate

R_EGO_FROM_CAM = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], np.float32)  # cam z fwd -> ego x


def _mounting():
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R_EGO_FROM_CAM
    T[:3, 3] = [1.5, 0.0, 1.5]
    return T


def test_frustum_centre_ray_points_straight_ahead():
    model = CameraLSS(pretrained=False, image_size=(64, 128))
    u0, v0 = 3 * STRIDE + STRIDE / 2 - 0.5, 1 * STRIDE + STRIDE / 2 - 0.5   # feature pixel (row 1, col 3)
    K = torch.tensor([[[100.0, 0, u0], [0, 100.0, v0], [0, 0, 1]]])
    ego = model.frustum_to_ego(K, torch.from_numpy(_mounting())[None])[0]  # (D, Hf, Wf, 3)
    d = torch.from_numpy(depth_bins()).float()
    torch.testing.assert_close(ego[:, 1, 3, 0], d + 1.5)                    # x = depth + mount x
    torch.testing.assert_close(ego[:, 1, 3, 1:], torch.tensor([0.0, 1.5]).expand(len(d), 2))


def test_splat_sums_features_into_the_right_cell():
    model = CameraLSS(pretrained=False, image_size=(64, 128))
    feats = torch.zeros(1, 1, 1, 2, 3)
    feats[0, 0, 0, 0] = torch.tensor([1.0, 2.0, 3.0])
    feats[0, 0, 0, 1] = torch.tensor([1.0, 1.0, 1.0])
    pts = torch.tensor([[[[[10.1, 0.1, 0.0], [10.2, 0.2, 0.0]]]]])            # same cell
    bev = model.splat(feats, pts)
    g = BevGrid()
    ix, iy = int((10.1 - g.x_min) / g.cell), int((0.1 - g.y_min) / g.cell)
    torch.testing.assert_close(bev[0, :, ix, iy], torch.tensor([2.0, 3.0, 4.0]))
    assert bev.sum() == 9.0


def test_depth_target_takes_nearest_point_per_cell():
    uv = np.array([[20, 20], [21, 22], [300, 100], [5000, 5]], np.float32)
    dm = np.array([12.3, 7.6, 30.0, 9.0], np.float32)
    t = depth_target(uv, dm)
    assert t[1, 1] == int(7.6 - 1.0) and t[100 // STRIDE, 300 // STRIDE] == 29
    assert (t >= 0).sum() == 2


def test_forward_backward_small_image():
    model = CameraLSS(pretrained=False, image_size=(64, 128))
    img = torch.randint(0, 255, (2, 3, 64, 128), dtype=torch.uint8)
    K = torch.tensor([[200.0, 0, 64], [0, 200.0, 32], [0, 0, 1]]).expand(2, 3, 3)
    hm, reg, dl = model(img, K, torch.from_numpy(_mounting()).expand(2, 4, 4))
    assert hm.shape == (2, 4, 128, 128) and dl.shape == (2, len(depth_bins()), 4, 8)
    tgt = torch.full((2, 4, 8), -1, dtype=torch.long)
    tgt[:, 2, 3] = 10
    loss = hm.mean() + reg.mean() + depth_loss(dl, tgt)
    loss.backward()
    assert torch.isfinite(loss)


def test_dataset_provides_resized_image_intrinsics_and_depth(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (800, 450), (100, 100, 100)).save(buf, format="JPEG")
    K = np.array([[630, 0, 400], [0, 630, 225], [0, 0, 1]], np.float32)
    arrays = {"radar": np.zeros((3, 8), np.float32), "boxes": np.zeros((0, 9), np.float32),
              "labels": np.zeros(0, np.int8), "box_lidar_pts": np.zeros(0, np.int32),
              "box_radar_pts": np.zeros(0, np.int32), "cam_intrinsic": K, "ego_from_cam": _mounting(),
              "depth_uv": np.array([[400, 225]], np.uint16), "depth_m": np.array([20.0], np.float16)}
    with sc.ShardWriter(tmp_path) as w:
        w.write(sc.CacheRecord("k0", buf.getvalue(), arrays, {"scene": "s", "split": "train"}))
    batch = collate(list(CacheDataset([tmp_path], "train", use_image=True)))
    assert batch["image"].shape == (1, 3, 448, 800) and batch["image"].dtype == torch.uint8
    assert abs(float(batch["cam_intrinsic"][0, 1, 1]) - 630 * 448 / 450) < 1e-3
    assert int((batch["depth_target"] >= 0).sum()) == 1
