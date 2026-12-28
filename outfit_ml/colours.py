"""Main colours of a cut-out item. Plain code, no ML.

Takes the visible pixels (alpha > 0), finds 3 colour clusters (small k-means),
and names each one with the nearest colour from a fashion palette, compared in
CIELAB so "nearest" matches what people see.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

# name -> sRGB. Kept short: these are what she can filter by in the app.
PALETTE: dict[str, tuple[int, int, int]] = {
    "black": (25, 25, 25),
    "white": (245, 245, 245),
    "grey": (140, 140, 140),
    "beige": (220, 200, 170),
    "brown": (120, 75, 45),
    "red": (190, 30, 40),
    "pink": (240, 170, 190),
    "orange": (235, 125, 40),
    "yellow": (240, 210, 60),
    "green": (70, 130, 70),
    "khaki": (140, 135, 90),
    "blue": (60, 110, 200),
    "light blue": (160, 195, 230),
    "navy": (30, 40, 80),
    "purple": (120, 70, 150),
}


@dataclass
class Colour:
    name: str
    hex: str
    share: float  # 0..1 of the item's visible area


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """(N, 3) uint8/float 0..255 sRGB -> (N, 3) CIELAB (D65)."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


_NAMES = list(PALETTE)
_PALETTE_LAB = _srgb_to_lab(np.array([PALETTE[n] for n in _NAMES]))


def _kmeans(x: np.ndarray, k: int, iters: int = 15, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centres = x[rng.choice(len(x), size=k, replace=False)]
    for _ in range(iters):
        labels = ((x[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
        new = np.array([x[labels == i].mean(0) if (labels == i).any() else centres[i] for i in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return centres, labels


def main_colours(cutout: Image.Image, k: int = 3, min_share: float = 0.12) -> list[Colour]:
    """Up to k named colours, biggest first. Ignores transparent background."""
    img = cutout.convert("RGBA")
    img.thumbnail((96, 96))  # plenty for colour, keeps it fast
    px = np.asarray(img).reshape(-1, 4)
    px = px[px[:, 3] > 128][:, :3]
    if len(px) < 20:
        return []
    lab = _srgb_to_lab(px)
    centres, labels = _kmeans(lab, min(k, len(px)))
    shares = np.bincount(labels, minlength=len(centres)) / len(labels)

    merged: dict[str, float] = {}  # palette name -> share (two clusters can get the same name)
    for centre, share in zip(centres, shares):
        name = _NAMES[int(((_PALETTE_LAB - centre) ** 2).sum(1).argmin())]
        merged[name] = merged.get(name, 0.0) + float(share)
    out = []
    for name, share in merged.items():
        if share < min_share:
            continue
        r, g, b = PALETTE[name]
        out.append(Colour(name=name, hex=f"#{r:02x}{g:02x}{b:02x}", share=round(share, 3)))
    return sorted(out, key=lambda c: -c.share)
