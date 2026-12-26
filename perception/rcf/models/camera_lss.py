"""Camera-only BEV detector (baseline): ResNet-18 image features lifted to BEV with Lift-Splat-Shoot (LSS).

Lift:   for every feature pixel the network predicts a depth distribution over D bins (1 m bins, 1-51 m)
        and a context vector; their outer product places the context along the camera ray.
Splat:  every (pixel, depth) point is moved to the ego frame with the camera intrinsics and mounting,
        and summed into its 0.4 m BEV cell.
Shoot:  the same BEV backbone + CenterPoint head as the radar baseline.
Depth is supervised by the cached lidar depth dots (nearest lidar return per feature cell), which is
what makes camera-only depth workable on a small budget.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rcf.models.bev import BevGrid
from rcf.models.centerpoint_head import CenterHead
from rcf.models.radar_baseline import BevBackbone

IMAGE_SIZE = (448, 800)          # H, W fed to the network
STRIDE = 16
DEPTH_MIN, DEPTH_MAX, DEPTH_STEP = 1.0, 51.0, 1.0
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def depth_bins() -> np.ndarray:
    """Bin centres in metres."""
    return np.arange(DEPTH_MIN, DEPTH_MAX, DEPTH_STEP) + DEPTH_STEP / 2


def depth_target(depth_uv: np.ndarray, depth_m: np.ndarray, image_size=IMAGE_SIZE, stride: int = STRIDE):
    """Nearest lidar depth per feature cell -> bin index (Hf, Wf) int64, -1 where no valid lidar point."""
    hf, wf = image_size[0] // stride, image_size[1] // stride
    nearest = np.full(hf * wf, np.inf, np.float32)
    if len(depth_m):
        u, v = depth_uv[:, 0].astype(np.int64) // stride, depth_uv[:, 1].astype(np.int64) // stride
        ok = (u >= 0) & (u < wf) & (v >= 0) & (v < hf)
        np.minimum.at(nearest, v[ok] * wf + u[ok], depth_m[ok].astype(np.float32))
    idx = np.floor((nearest - DEPTH_MIN) / DEPTH_STEP)
    valid = np.isfinite(nearest) & (idx >= 0) & (idx < len(depth_bins()))
    return np.where(valid, idx, -1).astype(np.int64).reshape(hf, wf)


class ImageEncoder(nn.Module):
    """ResNet-18 up to stride 32; stride-16 and stride-32 features fused at stride 16."""

    def __init__(self, pretrained: bool = True, out_ch: int = 256):
        super().__init__()
        import torchvision
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
        self.layer3, self.layer4 = r.layer3, r.layer4
        self.fuse = nn.Sequential(nn.Conv2d(256 + 512, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
                                  nn.ReLU(inplace=True))

    def forward(self, x):
        f3 = self.layer3(self.stem(x))
        f4 = F.interpolate(self.layer4(f3), size=f3.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([f3, f4], dim=1))


class CameraLSS(nn.Module):
    def __init__(self, num_classes: int = 4, grid: BevGrid = BevGrid(), context_ch: int = 64,
                 pretrained: bool = True, image_size=IMAGE_SIZE):
        super().__init__()
        self.grid, self.image_size, self.c = grid, image_size, context_ch
        self.d = len(depth_bins())
        self.encoder = ImageEncoder(pretrained)
        self.depth_net = nn.Conv2d(256, self.d + context_ch, 1)
        self.backbone = BevBackbone(context_ch)
        self.head = CenterHead(128, num_classes)
        hf, wf = image_size[0] // STRIDE, image_size[1] // STRIDE
        u = (torch.arange(wf, dtype=torch.float32) + 0.5) * STRIDE - 0.5
        v = (torch.arange(hf, dtype=torch.float32) + 0.5) * STRIDE - 0.5
        d = torch.from_numpy(depth_bins()).float()
        dd, vv, uu = torch.meshgrid(d, v, u, indexing="ij")
        self.register_buffer("frustum", torch.stack([uu, vv, dd], dim=-1), persistent=False)  # (D, Hf, Wf, 3)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def frustum_to_ego(self, K: torch.Tensor, ego_from_cam: torch.Tensor) -> torch.Tensor:
        """(B, D, Hf, Wf, 3) ego-frame positions of every frustum point."""
        f = self.frustum.unsqueeze(0)
        fx, fy = K[:, 0, 0].view(-1, 1, 1, 1), K[:, 1, 1].view(-1, 1, 1, 1)
        cx, cy = K[:, 0, 2].view(-1, 1, 1, 1), K[:, 1, 2].view(-1, 1, 1, 1)
        d = f[..., 2]
        cam = torch.stack([(f[..., 0] - cx) * d / fx, (f[..., 1] - cy) * d / fy, d.expand_as(cx * d)], dim=-1)
        R, t = ego_from_cam[:, :3, :3], ego_from_cam[:, :3, 3]
        return torch.einsum("bij,bdhwj->bdhwi", R, cam) + t.view(-1, 1, 1, 1, 3)

    def splat(self, feats: torch.Tensor, ego_pts: torch.Tensor) -> torch.Tensor:
        """feats (B, D, Hf, Wf, C), ego_pts (B, D, Hf, Wf, 3) -> BEV (B, C, NX, NY) by summing per cell."""
        g = self.grid
        b, c = feats.shape[0], feats.shape[-1]
        ix = ((ego_pts[..., 0] - g.x_min) / g.cell).floor().long()
        iy = ((ego_pts[..., 1] - g.y_min) / g.cell).floor().long()
        z = ego_pts[..., 2]
        valid = (ix >= 0) & (ix < g.nx) & (iy >= 0) & (iy < g.ny) & (z > -3.0) & (z < 5.0)
        cells = g.nx * g.ny
        flat = torch.where(valid, ix * g.ny + iy, torch.full_like(ix, cells))
        flat = flat + torch.arange(b, device=flat.device).view(-1, 1, 1, 1) * (cells + 1)
        canvas = feats.new_zeros(b * (cells + 1), c, dtype=torch.float32)
        canvas.index_add_(0, flat.reshape(-1), feats.reshape(-1, c).float())
        canvas = canvas.view(b, cells + 1, c)[:, :cells]
        return canvas.permute(0, 2, 1).reshape(b, c, g.nx, g.ny)

    def forward(self, images: torch.Tensor, K: torch.Tensor, ego_from_cam: torch.Tensor):
        """images (B, 3, H, W) uint8 or float in [0, 255]. Returns heatmap logits, regression, depth logits."""
        x = (images.float() / 255.0 - self.mean) / self.std
        feat = self.encoder(x)
        out = self.depth_net(feat)
        depth_logits, context = out[:, :self.d], out[:, self.d:]
        prob = depth_logits.float().softmax(dim=1)                                   # (B, D, Hf, Wf)
        lifted = prob.unsqueeze(-1) * context.float().permute(0, 2, 3, 1).unsqueeze(1)  # (B, D, Hf, Wf, C)
        with torch.autocast(device_type=images.device.type, enabled=False):
            bev = self.splat(lifted, self.frustum_to_ego(K.float(), ego_from_cam.float()))
        hm, reg = self.head(self.backbone(bev))
        return hm, reg, depth_logits


def depth_loss(depth_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over depth bins on feature cells that have a lidar point (0 if no cell has one, e.g. a
    batch in which every camera frame was dropped)."""
    if not (target >= 0).any():
        return depth_logits.float().sum() * 0.0
    return F.cross_entropy(depth_logits.float(), target, ignore_index=-1)
