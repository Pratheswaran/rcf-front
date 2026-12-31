import numpy as np
import torch

from rcf.export.deploy_model import (DeployableCamera, DeployableFusion, DeployableRadar, pad_points,
                                     radar_depth_prior_static)
from rcf.models.camera_lss import CameraLSS
from rcf.models.radar_baseline import RadarBaseline
from rcf.models.fusion import FusionBEV, radar_depth_prior


def _inputs(n=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    img = torch.randint(0, 255, (1, 3, 448, 800), generator=g).float()
    K = torch.tensor([[[633.0, 0, 400], [0, 633, 225], [0, 0, 1]]])
    E = torch.eye(4).unsqueeze(0)
    E[0, :3, :3] = torch.tensor([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
    E[0, :3, 3] = torch.tensor([1.7, 0, 1.5])
    pts = torch.zeros(1, n, 8)
    pts[0, :, 0] = torch.rand(n, generator=g) * 50
    pts[0, :, 1] = (torch.rand(n, generator=g) - 0.5) * 40
    pts[0, :, 3:] = torch.randn(n, 5, generator=g)
    mask = torch.ones(1, n, dtype=torch.bool)
    mask[0, -15:] = False
    return img, K, E, pts, mask


def test_static_depth_prior_matches_training_version():
    _, K, E, pts, mask = _inputs()
    a = radar_depth_prior(pts, mask, K, E)
    p, m = pad_points(pts, mask, 512)
    b = radar_depth_prior_static(p, m, K, E)
    assert torch.equal(a, b)


def test_deployable_fusion_matches_training_model():
    torch.manual_seed(0)
    model = FusionBEV(4, pretrained=False, gate=True).eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.1, 0.1)
            mod.running_var.uniform_(0.5, 1.5)
    img, K, E, pts, mask = _inputs()
    with torch.no_grad():
        hm, reg, _ = model(img, K, E, pts, mask)
        p, m = pad_points(pts, mask, 512)
        hm2, reg2 = DeployableFusion(model).eval()(img, K, E, p, m)
    assert torch.allclose(hm, hm2, atol=1e-5) and torch.allclose(reg, reg2, atol=1e-5)


def test_pad_points_truncates_and_masks():
    pts = torch.arange(30, dtype=torch.float32).view(1, 10, 3)
    mask = torch.tensor([[True] * 8 + [False] * 2])
    p, m = pad_points(pts, mask, 6)
    assert p.shape == (1, 6, 3) and m.tolist() == [[1.0] * 6]
    p, m = pad_points(pts, mask, 12)
    assert m[0, 8:].sum() == 0 and np.allclose(p[0, 10:].numpy(), 0)


def _randomise_bn(model):
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.1, 0.1)
            mod.running_var.uniform_(0.5, 1.5)


def test_deployable_radar_matches_training_model():
    torch.manual_seed(0)
    model = RadarBaseline(4).eval()
    _randomise_bn(model)
    _, _, _, pts, mask = _inputs()
    with torch.no_grad():
        hm, reg = model(pts, mask)
        p, m = pad_points(pts, mask, 512)
        hm2, reg2 = DeployableRadar(model).eval()(p, m)
    assert torch.allclose(hm, hm2, atol=1e-5) and torch.allclose(reg, reg2, atol=1e-5)


def test_deployable_camera_matches_training_model():
    torch.manual_seed(0)
    model = CameraLSS(4, pretrained=False).eval()
    _randomise_bn(model)
    img, K, E, _, _ = _inputs()
    with torch.no_grad():
        hm, reg, _ = model(img, K, E)
        hm2, reg2 = DeployableCamera(model).eval()(img, K, E)
    assert torch.allclose(hm, hm2, atol=1e-5) and torch.allclose(reg, reg2, atol=1e-5)
