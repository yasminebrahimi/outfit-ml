"""Turn a raw cutout into a tidy wardrobe image.

Steps: soften the mask edge, crop to the item, centre it on a square
transparent canvas with padding, resize, and encode as WebP.
No model needed, so this is fully unit-tested.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageFilter


@dataclass
class TidyResult:
    image: Image.Image            # RGBA, square
    bbox: tuple[int, int, int, int] | None  # item box in the ORIGINAL image (x0, y0, x1, y1)
    coverage: float               # share of original pixels that belong to the item (0–1)


def apply_mask(img: Image.Image, mask: Image.Image, feather: float = 1.0) -> Image.Image:
    """Use a greyscale mask (0–255, same size as img) as the alpha channel."""
    if mask.size != img.size:
        mask = mask.resize(img.size, Image.BILINEAR)
    mask = mask.convert("L")
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    out = img.convert("RGB").convert("RGBA")
    out.putalpha(mask)
    return out


def tidy(cutout: Image.Image, size: int = 1024, pad: float = 0.08, alpha_threshold: int = 20) -> TidyResult:
    """Crop to the item and centre it on a square transparent canvas."""
    cutout = cutout.convert("RGBA")
    alpha = cutout.getchannel("A")
    solid = alpha.point(lambda a: 255 if a > alpha_threshold else 0)
    bbox = solid.getbbox()

    total = cutout.width * cutout.height
    coverage = (sum(solid.histogram()[255:]) / total) if total else 0.0

    if bbox is None:  # nothing found: return an empty canvas
        return TidyResult(Image.new("RGBA", (size, size), (0, 0, 0, 0)), None, 0.0)

    item = cutout.crop(bbox)
    side = int(round(max(item.size) * (1 + 2 * pad)))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(item, ((side - item.width) // 2, (side - item.height) // 2), item)
    if side != size:
        canvas = canvas.resize((size, size), Image.LANCZOS)
    return TidyResult(canvas, bbox, round(coverage, 4))


def to_webp(img: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality, method=4)
    return buf.getvalue()
