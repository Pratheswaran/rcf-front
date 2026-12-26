"""Camera + radar BEV fusion detector (Week 5, v1).

Camera branch: the LSS camera baseline, but its depth network also sees a RADAR DEPTH PRIOR: radar points
projected into the image feature grid as one-hot depth bins (spread a few cells vertically, because the
2D radar has no reliable height). This is the radar-assisted view transform idea (CRN-style), simplified.
Radar branch: the pillar encoder of the radar baseline.
Fusion: both BEV maps are concatenated and mixed by a 3x3 conv, then the shared BEV backbone + CenterPoint head.
Reliability gate (Week 6, optional): a small conv net looks at both BEV maps and predicts, per BEV cell, a
weight in (0, 1) for each sensor; each map is scaled by its weight before mixing. Trained with modality
dropout and corruptions, it learns to down-weight a degraded sensor. The last gate map is kept in
``self.last_gate`` (B, 2, X, Y) for analysis and as a health signal.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from rcf.models.bev import BevGrid
from rcf.models.camera_lss import IMAGE_SIZE, STRIDE, CameraLSS, depth_bins
from rcf.models.radar_baseline import PointPillarEncoder

RADAR_PRIOR_ROWS = 2  # spread each radar hit +/- this many feature rows (height unknown)


def radar_depth_prior(points: torch.Tensor, mask: torch.Tensor, K: torch.Tensor, ego_from_cam: torch.Tensor,
                      image_size=IMAGE_SIZE, stride: int = STRIDE) -> torch.Tensor:
    """(B, D+1, Hf, Wf): one-hot radar depth bins per feature cell + log hit count."""
    d_bins = depth_bins()
    D, d0, step = len(d_bins), float(d_bins[0] - (d_bins[1] - d_bins[0]) / 2), float(d_bins[1] - d_bins[0])
    b, n, _ = points.shape
    hf, wf = image_size[0] // stride, image_size[1] // stride
    R, t = ego_from_cam[:, :3, :3], ego_from_cam[:, :3, 3]
    cam = torch.einsum("bji,bnj->bni", R, points[..., :3].float() - t.unsqueeze(1))      # R^T (p - t)
    z = cam[..., 2].clamp(min=1e-3)
    u = K[:, 0, 0].unsqueeze(1) * cam[..., 0] / z + K[:, 0, 2].unsqueeze(1)
    v = K[:, 1, 1].unsqueeze(1) * cam[..., 1] / z + K[:, 1, 2].unsqueeze(1)
    col, row = (u / stride).floor().long(), (v / stride).floor().long()
    dbin = ((cam[..., 2] - d0) / step).floor().long()
    prior = points.new_zeros(b, D + 1, hf, wf, dtype=torch.float32)
    base_ok = mask & (cam[..., 2] > 1.0) & (col >= 0) & (col < wf) & (dbin >= 0) & (dbin < D)
    bidx = torch.arange(b, device=points.device).unsqueeze(1).expand(b, n)
    for dr in range(-RADAR_PRIOR_ROWS, RADAR_PRIOR_ROWS + 1):
        r = row + dr
        ok = base_ok & (r >= 0) & (r < hf)
        if ok.any():
            prior[bidx[ok], dbin[ok], r[ok], col[ok]] = 1.0
            prior.index_put_((bidx[ok], torch.full_like(r[ok], D), r[ok], col[ok]),
                             torch.ones_like(r[ok], dtype=torch.float32), accumulate=True)
    prior[:, D] = torch.log1p(prior[:, D])
    return prior


class FusionBEV(nn.Module):
    def __init__(self, num_classes: int = 4, grid: BevGrid = BevGrid(), pretrained: bool = True,
                 image_size=IMAGE_SIZE, radar_depth: bool = True, gate: bool = False):
        super().__init__()
        self.grid, self.image_size, self.radar_depth = grid, image_size, radar_depth
        self.cam = CameraLSS(num_classes, grid, pretrained=pretrained, image_size=image_size)
        d = self.cam.d
        if radar_depth:  # depth net sees image features + radar prior
            self.cam.depth_net = nn.Sequential(
                nn.Conv2d(256 + d + 1, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                nn.Conv2d(256, d + self.cam.c, 1))
        self.radar = PointPillarEncoder(grid)
        self.fuse = nn.Sequential(nn.Conv2d(self.cam.c + self.radar.out_ch + 1, 128, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.gate = None
        if gate:
            self.gate = nn.Sequential(nn.Conv2d(self.cam.c + self.radar.out_ch + 1, 64, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64, 2, 1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.constant_(self.gate[-1].bias, 2.0)   # start nearly open (sigmoid(2) = 0.88)
        self.last_gate = None
        self.cam.backbone = self.cam.backbone.__class__(128)   # BEV backbone now takes the fused map
        self.head = self.cam.head

    def forward(self, images, K, ego_from_cam, points, point_mask):
        cam = self.cam
        x = (images.float() / 255.0 - cam.mean) / cam.std
        feat = cam.encoder(x)
        if self.radar_depth:
            with torch.autocast(device_type=images.device.type, enabled=False):
                prior = radar_depth_prior(points, point_mask, K.float(), ego_from_cam.float(), self.image_size)
            feat = torch.cat([feat, prior.to(feat.dtype)], dim=1)
        out = cam.depth_net(feat)
        depth_logits, context = out[:, :cam.d], out[:, cam.d:]
        prob = depth_logits.float().softmax(dim=1)
        lifted = prob.unsqueeze(-1) * context.float().permute(0, 2, 3, 1).unsqueeze(1)
        with torch.autocast(device_type=images.device.type, enabled=False):
            bev_cam = cam.splat(lifted, cam.frustum_to_ego(K.float(), ego_from_cam.float()))
            bev_radar = self.radar(points, point_mask)
        both = torch.cat([bev_cam, bev_radar], dim=1)
        if self.gate is not None:
            w = torch.sigmoid(self.gate(both).float())
            self.last_gate = w.detach()
            both = torch.cat([bev_cam * w[:, :1], bev_radar * w[:, 1:]], dim=1)
        fused = self.fuse(both)
        hm, reg = self.head(cam.backbone(fused))
        return hm, reg, depth_logits
