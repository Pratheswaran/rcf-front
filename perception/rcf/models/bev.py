"""Bird's-eye-view (BEV) grid definition and CenterPoint-style training targets.

Grid: x forward 0..51.2 m, y left -25.6..25.6 m, 0.4 m cells -> 128 x 128 (ego frame at camera time).
Tensors are laid out [channels, ix, iy] (first spatial axis = x/forward, second = y/left).

Targets per sample:
  heatmap  (C, NX, NY)  Gaussian peak at each object centre, one channel per class
  ind      (K,)         flattened centre cell index ix * NY + iy
  mask     (K,)         1 for real objects, 0 for padding
  reg      (K, 10)      dx, dy (sub-cell offset), z, log w, log l, log h, sin yaw, cos yaw, vx, vy
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REG_DIM = 10


@dataclass(frozen=True)
class BevGrid:
    x_min: float = 0.0
    x_max: float = 51.2
    y_min: float = -25.6
    y_max: float = 25.6
    cell: float = 0.4

    @property
    def nx(self) -> int:
        return int(round((self.x_max - self.x_min) / self.cell))

    @property
    def ny(self) -> int:
        return int(round((self.y_max - self.y_min) / self.cell))

    def inside(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x >= self.x_min) & (x < self.x_max) & (y >= self.y_min) & (y < self.y_max)

    def to_cell(self, x, y):
        """Continuous cell coordinates (float)."""
        return (np.asarray(x) - self.x_min) / self.cell, (np.asarray(y) - self.y_min) / self.cell


def draw_gaussian(heat: np.ndarray, cx: int, cy: int, radius: int) -> None:
    """Max-draw a 2D Gaussian with the given radius (cells) centred on (cx, cy)."""
    sigma = (2 * radius + 1) / 6.0
    xs = np.arange(-radius, radius + 1)
    g = np.exp(-(xs[:, None] ** 2 + xs[None, :] ** 2) / (2 * sigma ** 2))
    nx, ny = heat.shape
    x0, x1 = max(0, cx - radius), min(nx, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(ny, cy + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return
    patch = g[x0 - (cx - radius):x1 - (cx - radius), y0 - (cy - radius):y1 - (cy - radius)]
    np.maximum(heat[x0:x1, y0:y1], patch, out=heat[x0:x1, y0:y1])


def object_radius(w: float, l: float, cell: float, min_radius: int = 2) -> int:
    return max(min_radius, int(min(w, l) / cell / 2))


def build_targets(boxes: np.ndarray, labels: np.ndarray, grid: BevGrid, num_classes: int,
                  max_objects: int = 128, valid: np.ndarray | None = None):
    """boxes: (M, 9) x, y, z, w, l, h, yaw, vx, vy (ego frame); labels: (M,) class index."""
    heat = np.zeros((num_classes, grid.nx, grid.ny), np.float32)
    ind = np.zeros(max_objects, np.int64)
    mask = np.zeros(max_objects, np.float32)
    reg = np.zeros((max_objects, REG_DIM), np.float32)
    keep = grid.inside(boxes[:, 0], boxes[:, 1]) if len(boxes) else np.zeros(0, bool)
    if valid is not None:
        keep &= valid
    k = 0
    for b, c in zip(boxes[keep], labels[keep]):
        if k >= max_objects:
            break
        fx, fy = grid.to_cell(b[0], b[1])
        ix, iy = int(fx), int(fy)
        draw_gaussian(heat[int(c)], ix, iy, object_radius(b[3], b[4], grid.cell))
        ind[k] = ix * grid.ny + iy
        mask[k] = 1.0
        reg[k] = [fx - ix, fy - iy, b[2], np.log(max(b[3], 1e-3)), np.log(max(b[4], 1e-3)),
                  np.log(max(b[5], 1e-3)), np.sin(b[6]), np.cos(b[6]), b[7], b[8]]
        k += 1
    return heat, ind, mask, reg
