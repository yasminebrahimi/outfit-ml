"""Try the tagger on photos: python scripts/eval_tag.py samples/

Removes the background first (like the app), then prints the category guess,
confidence and colours for each photo. First run downloads FashionCLIP (~600 MB).
"""
import sys
from pathlib import Path

from PIL import Image

from outfit_ml.background import BackgroundRemover
from outfit_ml.colours import main_colours
from outfit_ml.tagger import Tagger

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
bg, tagger = BackgroundRemover(), Tagger()
print(f"device: {bg.device}\n")
for p in photos:
    cut = bg.remove(Image.open(p)).image
    t = tagger.tag(cut)
    runner_up = sorted(t.scores.items(), key=lambda kv: -kv[1])[1]
    colours = ", ".join(f"{c.name} {c.share:.0%}" for c in main_colours(cut))
    print(f"{p.name:32} {t.category:10} {t.confidence:5.0%}   (next: {runner_up[0]} {runner_up[1]:.0%})   {colours}")
