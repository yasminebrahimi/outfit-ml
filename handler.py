"""Hugging Face Inference Endpoints custom handler.

Deploy this repo as a model repo on the Hub, then create an Inference
Endpoint from it. HF calls EndpointHandler(data) for every request.

Request (JSON):
  {"inputs": "<base64 image>", "parameters": {"task": "remove-bg", "size": 1024}}
Response (JSON):
  {"image": "<base64 webp>", "bbox": [x0, y0, x1, y1] | null, "coverage": 0.31,
   "warning": "no_item_found" | "item_too_small" | null, "model": "ZhengPeng7/BiRefNet"}

FashionCLIP ("tag" task) is added to this handler in step 2.
"""
from __future__ import annotations

import base64
import io
from typing import Any

from PIL import Image, ImageOps

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # lets HF find outfit_ml/

from outfit_ml.background import BackgroundRemover


# BiRefNet needs these; install them if the server didn't
import importlib.util, subprocess
_missing = [p for p in ("timm", "kornia", "einops") if importlib.util.find_spec(p) is None]
if _missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

from outfit_ml.postprocess import to_webp

MAX_BYTES = 10 * 1024 * 1024


def decode_image(b64: str) -> Image.Image:
    raw = base64.b64decode(b64, validate=True)
    if len(raw) > MAX_BYTES:
        raise ValueError("image_too_large")
    img = Image.open(io.BytesIO(raw))
    img.load()
    return ImageOps.exif_transpose(img)  # phone photos are often stored rotated


class EndpointHandler:
    def __init__(self, path: str = "") -> None:
        self.bg = BackgroundRemover()

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        params = data.get("parameters") or {}
        task = params.get("task", "remove-bg")
        try:
            img = decode_image(data["inputs"])
        except Exception as exc:  # noqa: BLE001
            return {"error": "invalid_image", "detail": str(exc)}

        if task == "remove-bg":
            size = int(params.get("size", 1024))
            result = self.bg.remove(img, size=max(256, min(size, 2048)))
            warning = None
            if result.bbox is None:
                warning = "no_item_found"
            elif result.coverage < 0.02:
                warning = "item_too_small"
            return {
                "image": base64.b64encode(to_webp(result.image)).decode(),
                "bbox": list(result.bbox) if result.bbox else None,
                "coverage": result.coverage,
                "warning": warning,
                "model": self.bg.model_id,
            }

        return {"error": "unknown_task", "detail": task}
