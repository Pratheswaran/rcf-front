"""CenterPoint-style detection head, losses and decoding (BEV)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rcf.models.bev import REG_DIM, BevGrid

REG_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2)  # dx dy z logw logl logh sin cos vx vy


class CenterHead(nn.Module):
    def __init__(self, in_ch: int, num_classes: int, mid_ch: int = 64):
        super().__init__()
        self.hm = nn.Sequential(nn.Conv2d(in_ch, mid_ch, 3, padding=1), nn.ReLU(inplace=True),
                                nn.Conv2d(mid_ch, num_classes, 1))
        self.reg = nn.Sequential(nn.Conv2d(in_ch, mid_ch, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(mid_ch, REG_DIM, 1))
        nn.init.constant_(self.hm[-1].bias, -2.19)  # prior probability 0.1: stable start for focal loss

    def forward(self, x):
        return self.hm(x), self.reg(x)


def focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """CenterNet focal loss on Gaussian heatmaps, normalised by the number of objects."""
    pred = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = 1.0 - pos
    pos_loss = torch.log(pred) * (1 - pred) ** alpha * pos
    neg_loss = torch.log(1 - pred) * pred ** alpha * (1 - target) ** beta * neg
    num_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def regression_loss(reg_map: torch.Tensor, ind: torch.Tensor, mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Weighted L1 between predicted regression at object centres and targets."""
    b, c, nx, ny = reg_map.shape
    flat = reg_map.float().reshape(b, c, nx * ny).permute(0, 2, 1)          # (B, NX*NY, C)
    pred = flat.gather(1, ind.unsqueeze(-1).expand(-1, -1, c))          # (B, K, C)
    w = torch.tensor(REG_WEIGHTS, device=reg_map.device)
    l1 = (pred - target).abs() * w * mask.unsqueeze(-1)
    return l1.sum() / mask.sum().clamp(min=1.0)


@torch.no_grad()
def decode(hm_logits: torch.Tensor, reg_map: torch.Tensor, grid: BevGrid, top_k: int = 100,
           score_threshold: float = 0.05):
    """Peaks of the heatmap -> list (per sample) of arrays (K, 11): x y z w l h yaw vx vy score label."""
    heat = torch.sigmoid(hm_logits.float())
    peaks = heat * (F.max_pool2d(heat, 3, stride=1, padding=1) == heat).float()
    b, c, nx, ny = heat.shape
    scores, idx = peaks.reshape(b, -1).topk(top_k)
    labels = idx // (nx * ny)
    cell = idx % (nx * ny)
    ix, iy = cell // ny, cell % ny
    reg = reg_map.float().reshape(b, REG_DIM, nx * ny).permute(0, 2, 1)
    r = reg.gather(1, cell.unsqueeze(-1).expand(-1, -1, REG_DIM))
    x = (ix.float() + r[..., 0]) * grid.cell + grid.x_min
    y = (iy.float() + r[..., 1]) * grid.cell + grid.y_min
    dims = r[..., 3:6].clamp(max=4.0).exp()
    yaw = torch.atan2(r[..., 6], r[..., 7])
    out = torch.stack([x, y, r[..., 2], dims[..., 0], dims[..., 1], dims[..., 2], yaw, r[..., 8], r[..., 9],
                       scores, labels.float()], dim=-1).cpu().numpy()
    return [o[o[:, 9] >= score_threshold] for o in out]
