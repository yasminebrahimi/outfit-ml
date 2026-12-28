"""Model 1: background removal with BiRefNet (MIT licence).

Loads ZhengPeng7/BiRefNet from the Hugging Face Hub and predicts a
foreground mask for a clothing photo.
"""
from __future__ import annotations

import torch
from PIL import Image
from torchvision import transforms

from outfit_ml.postprocess import TidyResult, apply_mask, tidy

MODEL_ID = "ZhengPeng7/BiRefNet"
# Pinned: the exact version we tested (weights + its remote code). Change on purpose, after testing.
MODEL_REVISION = "ee8863f3d5a45cee9a24359528309b5b8b8ced06"
INPUT_SIZE = 1024  # BiRefNet is trained at 1024 x 1024


class BackgroundRemover:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None,
                 revision: str | None = MODEL_REVISION) -> None:
        from transformers import AutoModelForImageSegmentation

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForImageSegmentation.from_pretrained(model_id, revision=revision,
                                                                   trust_remote_code=True)
        self.model.to(self.device, dtype=self.dtype).eval()
        self.preprocess = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def mask(self, img: Image.Image) -> Image.Image:
        """Greyscale mask (0–255) at the image's own size."""
        rgb = img.convert("RGB")
        x = self.preprocess(rgb).unsqueeze(0).to(self.device, dtype=self.dtype)
        pred = self.model(x)[-1].sigmoid()[0, 0].float().cpu()
        mask = transforms.functional.to_pil_image(pred)
        return mask.resize(rgb.size, Image.BILINEAR)

    def remove(self, img: Image.Image, size: int = 1024) -> TidyResult:
        """Photo in → tidy square cutout out."""
        img = _limit(img)
        cutout = apply_mask(img, self.mask(img))
        return tidy(cutout, size=size)


def _limit(img: Image.Image, max_side: int = 2048) -> Image.Image:
    """Phone photos can be 4000+ px; cap them to save time and memory."""
    img = img.copy()
    img.thumbnail((max_side, max_side))
    return img
