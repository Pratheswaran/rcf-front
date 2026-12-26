"""Tests for BEV targets, CenterPoint head/decoding, radar baseline model, cache dataset and evaluation."""
import io

import numpy as np
import pytest
import torch
from PIL import Image

from rcf.data import sample_cache as sc
from rcf.eval.detection import average_precision, evaluate
from rcf.models.bev import BevGrid, build_targets
from rcf.models.centerpoint_head import decode, focal_loss, regression_loss
from rcf.models.radar_baseline import RadarBaseline
from rcf.train.cache_dataset import CacheDataset, collate

G = BevGrid()
BOX = np.array([[20.3, -3.1, 0.9, 1.9, 4.6, 1.6, 0.4, 5.0, 0.5]], np.float32)  # x y z w l h yaw vx vy


def test_targets_then_decode_recover_the_box():
    heat, ind, mask, reg = build_targets(BOX, np.array([0]), G, 4)
    assert heat.shape == (4, 128, 128) and heat.max() == 1.0 and mask.sum() == 1
    logits = torch.full((1, 4, 128, 128), -10.0)
    logits[0, 0].view(-1)[ind[0]] = 10.0
    reg_map = torch.zeros(1, 10, 128, 128)
    reg_map[0].view(10, -1)[:, ind[0]] = torch.from_numpy(reg[0])
    det = decode(logits, reg_map, G)[0]
    assert len(det) == 1 and det[0, 10] == 0
    np.testing.assert_allclose(det[0, :9], BOX[0], atol=1e-4)


def test_boxes_outside_grid_or_unobservable_are_skipped():
    boxes = np.vstack([BOX, BOX])
    boxes[1, 0] = 80.0
    _, _, mask, _ = build_targets(boxes, np.array([0, 0]), G, 4)
    assert mask.sum() == 1
    _, _, mask, _ = build_targets(BOX, np.array([0]), G, 4, valid=np.array([False]))
    assert mask.sum() == 0


def test_model_forward_loss_and_backward():
    model = RadarBaseline()
    pts = torch.randn(2, 50, 8) * 5
    pts[..., 0] = pts[..., 0].abs() + 5
    mask = torch.ones(2, 50, dtype=torch.bool)
    mask[1, 30:] = False
    hm, reg = model(pts, mask)
    assert hm.shape == (2, 4, 128, 128) and reg.shape == (2, 10, 128, 128)
    heat, ind, m, r = build_targets(BOX, np.array([0]), G, 4)
    t = lambda a: torch.from_numpy(np.stack([a, a]))
    loss = focal_loss(hm, t(heat)) + 0.25 * regression_loss(reg, t(ind), t(m), t(r))
    loss.backward()
    assert torch.isfinite(loss) and model.encoder.mlp[0].weight.grad is not None


def test_padding_points_do_not_change_the_output():
    model = RadarBaseline().eval()
    pts = torch.randn(1, 20, 8) * 5
    pts[..., 0] = pts[..., 0].abs() + 5
    a = model(pts, torch.ones(1, 20, dtype=torch.bool))[0]
    padded = torch.cat([pts, torch.full((1, 5, 8), 99.0)], dim=1)
    pm = torch.cat([torch.ones(1, 20, dtype=torch.bool), torch.zeros(1, 5, dtype=torch.bool)], dim=1)
    b = model(padded, pm)[0]
    assert torch.allclose(a, b, atol=1e-5)


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="JPEG")
    return buf.getvalue()


def test_cache_dataset_streams_split_and_collates(tmp_path):
    with sc.ShardWriter(tmp_path, samples_per_shard=3) as w:
        for i in range(8):
            arrays = {"radar": np.random.rand(10 + i, 8).astype(np.float32) * 20, "boxes": BOX,
                      "labels": np.array([0], np.int8), "box_lidar_pts": np.array([5], np.int32),
                      "box_radar_pts": np.array([1], np.int32)}
            w.write(sc.CacheRecord(f"k{i}", _jpeg(), arrays, {"scene": "s", "split": "train" if i < 6 else "val"}))
    ds = CacheDataset([tmp_path], "train", shuffle=True, buffer_size=4)
    items = list(ds)
    assert sorted(s["key"] for s in items) == [f"k{i}" for i in range(6)]
    batch = collate(items[:3])
    assert batch["points"].shape[0] == 3 and batch["heatmap"].shape == (3, 4, 128, 128)
    assert len(list(CacheDataset([tmp_path], "val"))) == 2


def test_ap_perfect_and_empty():
    assert average_precision(np.array([True] * 10), 10) == pytest.approx(1.0)
    assert average_precision(np.array([], bool), 10) == 0.0


def test_evaluate_perfect_detections_and_false_positives():
    gt = [BOX.copy() for _ in range(5)]
    lab = [np.array([0]) for _ in range(5)]
    perfect = [np.hstack([BOX, [[0.9, 0]]]) for _ in range(5)]
    r = evaluate(perfect, gt, lab)
    assert r["per_class"]["car"]["map"] == pytest.approx(1.0) and r["per_class"]["car"]["ate_m"] == pytest.approx(0)
    shifted = [np.hstack([BOX + [[10, 0, 0, 0, 0, 0, 0, 0, 0]], [[0.9, 0]]]) for _ in range(5)]
    assert evaluate(shifted, gt, lab)["per_class"]["car"]["map"] == 0.0
