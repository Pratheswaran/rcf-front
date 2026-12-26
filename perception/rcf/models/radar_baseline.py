"""Radar-only BEV detector (baseline): pillar-style point encoder + small 2D CNN + CenterPoint head.

Each radar point (from the 5-scan, ego- and Doppler-compensated cloud) gets a feature vector
  x, y, z, rcs, vx, vy, age, dyn_prop, offset-to-cell-centre x, y
which an MLP lifts to 64 channels; points in the same 0.4 m cell are max-pooled ("pillar"), plus a
log point-count channel. The resulting sparse BEV image goes through a ResNet-style 2D backbone.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rcf.models.bev import BevGrid
from rcf.models.centerpoint_head import CenterHead

POINT_FEATURES = 10


class PointPillarEncoder(nn.Module):
    def __init__(self, grid: BevGrid, out_ch: int = 64):
        super().__init__()
        self.grid = grid
        self.out_ch = out_ch
        self.mlp = nn.Sequential(nn.Linear(POINT_FEATURES, 64), nn.ReLU(inplace=True), nn.Linear(64, out_ch))

    def forward(self, points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """points (B, N, 8) radar columns x y z rcs vx vy age dyn_prop; mask (B, N) bool -> (B, C+1, NX, NY)."""
        g = self.grid
        b, n, _ = points.shape
        fx = (points[..., 0] - g.x_min) / g.cell
        fy = (points[..., 1] - g.y_min) / g.cell
        ix, iy = fx.floor().long(), fy.floor().long()
        valid = mask & (ix >= 0) & (ix < g.nx) & (iy >= 0) & (iy < g.ny)
        feats = torch.cat([points, ((fx - ix - 0.5) * g.cell).unsqueeze(-1),
                           ((fy - iy - 0.5) * g.cell).unsqueeze(-1)], dim=-1)
        f = F.relu(self.mlp(feats.float()))                                   # (B, N, C), >= 0
        cells = g.nx * g.ny
        flat_idx = (ix.clamp(0, g.nx - 1) * g.ny + iy.clamp(0, g.ny - 1))     # (B, N)
        flat_idx = torch.where(valid, flat_idx, torch.full_like(flat_idx, cells))  # invalid -> dump cell
        canvas = f.new_zeros(b, cells + 1, self.out_ch)
        canvas.scatter_reduce_(1, flat_idx.unsqueeze(-1).expand(-1, -1, self.out_ch), f, reduce="amax",
                               include_self=True)
        count = f.new_zeros(b, cells + 1).scatter_add_(1, flat_idx, valid.float())
        canvas = torch.cat([canvas, torch.log1p(count).unsqueeze(-1)], dim=-1)[:, :cells]
        return canvas.permute(0, 2, 1).reshape(b, self.out_ch + 1, g.nx, g.ny)


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = None if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.skip is None else self.skip(x)))


class BevBackbone(nn.Module):
    """Three stages (1/1, 1/2, 1/4), upsampled back to full resolution and concatenated."""

    def __init__(self, cin: int, ch=(64, 128, 128), out_ch: int = 128):
        super().__init__()
        self.s1 = nn.Sequential(BasicBlock(cin, ch[0]), BasicBlock(ch[0], ch[0]))
        self.s2 = nn.Sequential(BasicBlock(ch[0], ch[1], 2), BasicBlock(ch[1], ch[1]))
        self.s3 = nn.Sequential(BasicBlock(ch[1], ch[2], 2), BasicBlock(ch[2], ch[2]))
        self.fuse = nn.Sequential(nn.Conv2d(sum(ch), out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
                                  nn.ReLU(inplace=True))

    def forward(self, x):
        f1 = self.s1(x)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        size = f1.shape[-2:]
        up = [f1, F.interpolate(f2, size=size, mode="bilinear", align_corners=False),
              F.interpolate(f3, size=size, mode="bilinear", align_corners=False)]
        return self.fuse(torch.cat(up, dim=1))


class RadarBaseline(nn.Module):
    def __init__(self, num_classes: int = 4, grid: BevGrid = BevGrid()):
        super().__init__()
        self.grid = grid
        self.encoder = PointPillarEncoder(grid)
        self.backbone = BevBackbone(self.encoder.out_ch + 1)
        self.head = CenterHead(128, num_classes)

    def forward(self, points: torch.Tensor, mask: torch.Tensor):
        with torch.autocast(device_type=points.device.type, enabled=False):
            bev = self.encoder(points, mask)       # scatter in float32
        return self.head(self.backbone(bev))
