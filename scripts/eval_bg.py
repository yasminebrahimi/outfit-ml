"""Run background removal on a folder of test photos and build a review sheet.

Usage:
    python scripts/eval_bg.py samples/ out/

Writes each cutout as WebP plus out/review.jpg: original | cutout on grey,
one row per photo, so you can judge edges, hangers, hands and beds at a glance.
Also prints time per image and flags photos where little or nothing was found.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

from outfit_ml.background import BackgroundRemover
from outfit_ml.postprocess import to_webp

THUMB = 320


def main(src: str, dst: str) -> None:
    src_dir, out_dir = Path(src), Path(dst)
    out_dir.mkdir(parents=True, exist_ok=True)
    photos = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".heic"})
    if not photos:
        sys.exit(f"No photos in {src_dir}")

    bg = BackgroundRemover()
    rows, times = [], []
    for p in photos:
        img = ImageOps.exif_transpose(Image.open(p))
        t0 = time.perf_counter()
        res = bg.remove(img)
        times.append(time.perf_counter() - t0)
        (out_dir / f"{p.stem}.webp").write_bytes(to_webp(res.image))

        flag = "NOTHING FOUND" if res.bbox is None else ("SMALL" if res.coverage < 0.02 else "")
        print(f"{p.name:40s} {times[-1]:5.2f}s  coverage={res.coverage:.2f} {flag}")

        left = img.convert("RGB"); left.thumbnail((THUMB, THUMB))
        right = Image.new("RGB", (THUMB, THUMB), (200, 200, 200))
        cut = res.image.copy(); cut.thumbnail((THUMB, THUMB))
        right.paste(cut, ((THUMB - cut.width) // 2, (THUMB - cut.height) // 2), cut)
        row = Image.new("RGB", (THUMB * 2, THUMB), "white")
        row.paste(left, ((THUMB - left.width) // 2, (THUMB - left.height) // 2))
        row.paste(right, (THUMB, 0))
        rows.append(row)

    sheet = Image.new("RGB", (THUMB * 2, THUMB * len(rows)), "white")
    for i, r in enumerate(rows):
        sheet.paste(r, (0, i * THUMB))
    sheet.save(out_dir / "review.jpg", quality=85)
    warm = times[1:] or times  # first call includes warm-up
    print(f"\n{len(photos)} photos, avg {sum(warm) / len(warm):.2f}s per image (after warm-up)")
    print(f"Review sheet: {out_dir / 'review.jpg'}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
