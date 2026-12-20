"""Landmark detector: a small U-Net that outputs one position map per landmark.

Input: an attenuation image at 0.9 mm per pixel on a square canvas, turned into two channels
(overall brightness and local contrast) by ``prepare``, plus six constant channels saying which
of the standard views it is (known from the film's header).

Output per landmark: a map over the image whose softmax is "where is this landmark", and one
number for "is it in the picture at all". The map's peak is the position and its spread is the
uncertainty, which decides the mark's confidence grade.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PIXEL_MM = 0.9
CANVAS = 480
VIEWS = ("foot-ap", "foot-oblique", "foot-lateral", "ankle-ap", "ankle-oblique", "ankle-lateral")


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = int(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = (k / k.sum())[None, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k[:, :, None, :])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k[:, :, :, None])


def prepare(attn: torch.Tensor) -> torch.Tensor:
    """(B, 1, H, W) attenuation (0 = air or outside the field) -> (B, 2, H, W) network input.

    Channel 0 is brightness scaled by the image's own bright end, so the unknown contrast curve's
    scale drops out. Channel 1 is local contrast (the image minus its 7 mm blur, divided by the
    local spread), which looks alike in real and simulated films: bone edges, not tissue depth.
    """
    a = attn.clamp(min=0)
    flat = a.flatten(1)
    q = torch.stack(
        [row[row > 0.05].quantile(0.99) if (row > 0.05).sum() > 50 else row.new_tensor(1.0) for row in flat]
    )
    bright = (a / q[:, None, None, None].clamp(min=1e-3)).clamp(max=1.3)
    low = _blur(a, 8.0)
    high = a - low
    local = (high / (_blur(high * high, 8.0).clamp(min=0).sqrt() + 0.05)).clamp(-3, 3) / 3
    return torch.cat([bright, local], 1)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
    )


class Detector(nn.Module):
    def __init__(self, n_landmarks: int, width: tuple[int, ...] = (32, 64, 128, 256, 384)):
        super().__init__()
        self.down = nn.ModuleList()
        cin = 2 + len(VIEWS)
        for w in width:
            self.down.append(_block(cin, w))
            cin = w
        self.up = nn.ModuleList(_block(width[i] + width[i - 1], width[i - 1]) for i in range(len(width) - 1, 0, -1))
        self.maps = nn.Conv2d(width[0], n_landmarks, 1)
        self.present = nn.Linear(width[-1], n_landmarks)

    def forward(self, x: torch.Tensor, view: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, 2, H, W) from ``prepare``; view: (B,) index into VIEWS. Returns maps (B, L, H, W) and presence logits (B, L)."""
        onehot = F.one_hot(view, len(VIEWS)).to(x.dtype)[:, :, None, None].expand(-1, -1, *x.shape[2:])
        h = torch.cat([x, onehot], 1)
        skips = []
        for i, blk in enumerate(self.down):
            h = blk(h if i == 0 else F.max_pool2d(h, 2))
            skips.append(h)
        present = self.present(h.mean((2, 3)))
        for blk, skip in zip(self.up, reversed(skips[:-1])):
            h = blk(torch.cat([F.interpolate(h, size=skip.shape[2:], mode="bilinear", align_corners=False), skip], 1))
        return self.maps(h), present


def decode(maps: torch.Tensor, window: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Maps (B, L, H, W) -> positions (B, L, 2) as x, y pixels, spread (B, L) in pixels, peak probability (B, L).

    Position: the brightest pixel, refined by the probability-weighted mean around it. Spread:
    root-mean-square distance of the whole map's probability from that position, so a map with
    two candidate spots reports a large spread.
    """
    B, L, H, W = maps.shape
    p = maps.flatten(2).float().softmax(-1).reshape(B, L, H, W)
    peak, idx = p.flatten(2).max(-1)
    py, px = idx // W, idx % W
    ys = torch.arange(H, device=maps.device, dtype=torch.float32)[None, None, :, None]
    xs = torch.arange(W, device=maps.device, dtype=torch.float32)[None, None, None, :]
    near = ((ys - py[..., None, None]).abs() <= window) & ((xs - px[..., None, None]).abs() <= window)
    w = p * near
    wsum = w.sum((2, 3)).clamp(min=1e-12)
    x, y = (w * xs).sum((2, 3)) / wsum, (w * ys).sum((2, 3)) / wsum
    d2 = (xs - x[..., None, None]) ** 2 + (ys - y[..., None, None]) ** 2
    spread = (p * d2).sum((2, 3)).sqrt()
    return torch.stack([x, y], -1), spread, peak
