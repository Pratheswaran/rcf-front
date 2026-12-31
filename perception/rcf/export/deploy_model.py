"""Deployment form of the fusion model: same weights, static and exportable operations only (Week 9).

The training model (rcf.models.fusion.FusionBEV) uses operations that ONNX / TensorRT cannot compile:
boolean indexing with data-dependent sizes and a Python ``if`` (radar depth prior), ``index_add_``
(lift-splat) and in-place ``scatter_reduce_`` (radar pillars). ``DeployableFusion`` re-implements the same
forward pass with fixed-size scatters into a "dump" slot for invalid entries, sharing the trained
sub-modules. ``tests/test_export.py`` checks that both give the same outputs.

Fixed input shapes (batch 1, so a TensorRT engine can be built for them):
    image          (1, 3, 448, 800) float32, values 0..255
    K              (1, 3, 3)        float32, intrinsics at 448 x 800
    ego_from_cam   (1, 4, 4)        float32
    points         (1, P, 8)        float32 radar points (x y z rcs vx vy age dyn_prop), zero padded
    point_mask     (1, P)           float32, 1 = real point
Outputs: heatmap logits (1, n_classes, 128, 128), regression (1, 10, 128, 128).

The single-sensor fallback models (ADR-0011, REQ_SYS_017) get the same treatment (Week 12, Step 76):
``DeployableRadar`` (rcf.models.radar_baseline.RadarBaseline; inputs points, point_mask) and
``DeployableCamera`` (rcf.models.camera_lss.CameraLSS; inputs image, K, ego_from_cam), sharing the static
scatter code with the fusion wrapper.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rcf.models.camera_lss import IMAGE_SIZE, STRIDE, CameraLSS, depth_bins
from rcf.models.fusion import RADAR_PRIOR_ROWS, FusionBEV
from rcf.models.radar_baseline import RadarBaseline

MAX_POINTS = 1024


def radar_depth_prior_static(points, mask, K, ego_from_cam, image_size=IMAGE_SIZE, stride=STRIDE):
    """Same result as rcf.models.fusion.radar_depth_prior, with fixed-size scatters (mask is float 0/1)."""
    bins = depth_bins()
    D = len(bins)
    d0, step = float(bins[0] - (bins[1] - bins[0]) / 2), float(bins[1] - bins[0])
    b, n, _ = points.shape
    hf, wf = image_size[0] // stride, image_size[1] // stride
    R, t = ego_from_cam[:, :3, :3], ego_from_cam[:, :3, 3]
    cam = torch.einsum("bji,bnj->bni", R, points[..., :3] - t.unsqueeze(1))
    z = cam[..., 2].clamp(min=1e-3)
    u = K[:, 0, 0].unsqueeze(1) * cam[..., 0] / z + K[:, 0, 2].unsqueeze(1)
    v = K[:, 1, 1].unsqueeze(1) * cam[..., 1] / z + K[:, 1, 2].unsqueeze(1)
    col, row = torch.floor(u / stride), torch.floor(v / stride)
    dbin = torch.floor((cam[..., 2] - d0) / step)
    base_ok = (mask > 0.5) & (cam[..., 2] > 1.0) & (col >= 0) & (col < wf) & (dbin >= 0) & (dbin < D)
    bidx = torch.arange(b, device=points.device, dtype=points.dtype).view(b, 1).expand(b, n)
    total = b * (D + 1) * hf * wf
    dump = float(total)                            # one extra slot that collects every invalid entry
    one_idx, cnt_idx = [], []
    for dr in range(-RADAR_PRIOR_ROWS, RADAR_PRIOR_ROWS + 1):
        r = row + dr
        ok = base_ok & (r >= 0) & (r < hf)
        one_idx.append(torch.where(ok, ((bidx * (D + 1) + dbin) * hf + r) * wf + col, torch.full_like(r, dump)))
        cnt_idx.append(torch.where(ok, ((bidx * (D + 1) + D) * hf + r) * wf + col, torch.full_like(r, dump)))
    one_idx = torch.cat(one_idx, dim=1).reshape(-1).long()
    cnt_idx = torch.cat(cnt_idx, dim=1).reshape(-1).long()
    ones = torch.ones_like(one_idx, dtype=torch.float32)
    flat = torch.zeros(total + 1, dtype=torch.float32, device=points.device)
    flat = flat.scatter_reduce(0, one_idx, ones, reduce="amax", include_self=True)   # one-hot (set to 1)
    flat = flat.scatter_add(0, cnt_idx, ones)                                         # hit counts
    prior = flat[:total].reshape(b, D + 1, hf, wf)
    return torch.cat([prior[:, :D], torch.log1p(prior[:, D:])], dim=1)


def splat_static(grid, feats, ego_pts):
    """Same as CameraLSS.splat (sum per BEV cell) with scatter_add instead of index_add_."""
    g = grid
    b, c = feats.shape[0], feats.shape[-1]
    ix = torch.floor((ego_pts[..., 0] - g.x_min) / g.cell)
    iy = torch.floor((ego_pts[..., 1] - g.y_min) / g.cell)
    z = ego_pts[..., 2]
    valid = (ix >= 0) & (ix < g.nx) & (iy >= 0) & (iy < g.ny) & (z > -3.0) & (z < 5.0)
    cells = g.nx * g.ny
    bofs = torch.arange(b, device=feats.device, dtype=ix.dtype).view(-1, 1, 1, 1) * (cells + 1)
    flat = (torch.where(valid, ix * g.ny + iy, torch.full_like(ix, float(cells))) + bofs).reshape(-1, 1).long()
    canvas = torch.zeros(b * (cells + 1), c, dtype=torch.float32, device=feats.device)
    canvas = canvas.scatter_add(0, flat.expand(-1, c), feats.reshape(-1, c))
    canvas = canvas.view(b, cells + 1, c)[:, :cells]
    return canvas.permute(0, 2, 1).reshape(b, c, g.nx, g.ny)


def radar_bev_static(enc, grid, points, mask):
    """Same as PointPillarEncoder.forward without in-place ops (mask is float 0/1)."""
    g = grid
    b, n, _ = points.shape
    fx = (points[..., 0] - g.x_min) / g.cell
    fy = (points[..., 1] - g.y_min) / g.cell
    ix, iy = torch.floor(fx), torch.floor(fy)
    valid = (mask > 0.5) & (ix >= 0) & (ix < g.nx) & (iy >= 0) & (iy < g.ny)
    feats = torch.cat([points, ((fx - ix - 0.5) * g.cell).unsqueeze(-1),
                       ((fy - iy - 0.5) * g.cell).unsqueeze(-1)], dim=-1)
    f = F.relu(enc.mlp(feats))
    cells = g.nx * g.ny
    idx = ix.clamp(0, g.nx - 1) * g.ny + iy.clamp(0, g.ny - 1)
    idx = torch.where(valid, idx, torch.full_like(idx, float(cells))).long()
    canvas = torch.zeros(b, cells + 1, enc.out_ch, dtype=torch.float32, device=points.device)
    canvas = canvas.scatter_reduce(1, idx.unsqueeze(-1).expand(-1, -1, enc.out_ch), f, reduce="amax",
                                   include_self=True)
    count = torch.zeros(b, cells + 1, dtype=torch.float32, device=points.device)
    count = count.scatter_add(1, idx, valid.float())
    canvas = torch.cat([canvas, torch.log1p(count).unsqueeze(-1)], dim=-1)[:, :cells]
    return canvas.permute(0, 2, 1).reshape(b, enc.out_ch + 1, g.nx, g.ny)


class DeployableFusion(nn.Module):
    """Wraps a trained FusionBEV; forward() is export-friendly and numerically equivalent."""

    def __init__(self, model: FusionBEV):
        super().__init__()
        if not model.radar_depth:
            raise ValueError("deployment form implemented for the radar-depth-prior model only")
        self.m = model
        self.grid = model.grid

    def splat(self, feats, ego_pts):
        return splat_static(self.grid, feats, ego_pts)

    def radar_bev(self, points, mask):
        return radar_bev_static(self.m.radar, self.grid, points, mask)

    def forward(self, image, K, ego_from_cam, points, point_mask):
        m, cam = self.m, self.m.cam
        x = (image / 255.0 - cam.mean) / cam.std
        feat = cam.encoder(x)
        prior = radar_depth_prior_static(points, point_mask, K, ego_from_cam, m.image_size)
        out = cam.depth_net(torch.cat([feat, prior], dim=1))
        depth_logits, context = out[:, :cam.d], out[:, cam.d:]
        prob = depth_logits.softmax(dim=1)
        lifted = prob.unsqueeze(-1) * context.permute(0, 2, 3, 1).unsqueeze(1)
        bev_cam = self.splat(lifted, cam.frustum_to_ego(K, ego_from_cam))
        bev_radar = self.radar_bev(points, point_mask)
        both = torch.cat([bev_cam, bev_radar], dim=1)
        if m.gate is not None:
            w = torch.sigmoid(m.gate(both))
            both = torch.cat([bev_cam * w[:, :1], bev_radar * w[:, 1:]], dim=1)
        hm, reg = m.head(cam.backbone(m.fuse(both)))
        return hm, reg


class DeployableRadar(nn.Module):
    """Radar-only fallback model (RadarBaseline) in export-friendly form: forward(points, point_mask)."""

    def __init__(self, model: RadarBaseline):
        super().__init__()
        self.m, self.grid = model, model.grid

    def forward(self, points, point_mask):
        bev = radar_bev_static(self.m.encoder, self.grid, points, point_mask)
        return self.m.head(self.m.backbone(bev))


class DeployableCamera(nn.Module):
    """Camera-only fallback model (CameraLSS) in export-friendly form: forward(image, K, ego_from_cam)."""

    def __init__(self, model: CameraLSS):
        super().__init__()
        self.m, self.grid = model, model.grid

    def forward(self, image, K, ego_from_cam):
        cam = self.m
        x = (image / 255.0 - cam.mean) / cam.std
        out = cam.depth_net(cam.encoder(x))
        depth_logits, context = out[:, :cam.d], out[:, cam.d:]
        prob = depth_logits.softmax(dim=1)
        lifted = prob.unsqueeze(-1) * context.permute(0, 2, 3, 1).unsqueeze(1)
        bev = splat_static(self.grid, lifted, cam.frustum_to_ego(K, ego_from_cam))
        return cam.head(cam.backbone(bev))


def pad_points(points: torch.Tensor, mask: torch.Tensor, max_points: int = MAX_POINTS):
    """(B, N, 8) + bool mask -> fixed (B, max_points, 8) + float mask; keeps the first max_points (newest scans)."""
    b, n, c = points.shape
    out = points.new_zeros(b, max_points, c)
    m = points.new_zeros(b, max_points)
    k = min(n, max_points)
    out[:, :k] = points[:, :k]
    m[:, :k] = mask[:, :k].float()
    return out, m
