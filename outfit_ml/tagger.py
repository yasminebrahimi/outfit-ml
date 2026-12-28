"""Model 2: FashionCLIP (MIT licence) for the category guess and a style fingerprint.

- Category: zero-shot. We describe each category in a few words ("a jacket", "a coat", …)
  and pick the one whose text is closest to the photo. No training needed.
- Embedding: 512 numbers that describe the item's look. Similar items have similar
  numbers, so the API can find "goes with" items with pgvector.
"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

MODEL_ID = "patrickjohncyh/fashion-clip"
# Pinned: the exact version we tested. Change on purpose, after testing.
MODEL_REVISION = "7e3ba62ce16b379a1ab479346b66f192e76f51b7"

# Must match the API's categories. Several phrasings per category make the guess steadier.
CATEGORY_PROMPTS: dict[str, list[str]] = {
    "top": ["a top", "a t-shirt", "a blouse", "a shirt", "a tank top", "a sweater", "a corset top", "a crop top"],
    "bottom": ["trousers", "jeans", "a skirt", "shorts", "leggings"],
    "dress": ["a dress", "a jumpsuit", "a gown"],
    "outerwear": ["a jacket", "a coat", "a blazer", "a puffer jacket", "a trench coat"],
    "shoes": ["shoes", "sneakers", "boots", "heels", "sandals"],
    "bag": ["a bag", "a handbag", "a backpack", "a tote bag"],
    "accessory": ["a hat", "a scarf", "a belt", "sunglasses", "jewelry"],
}


@dataclass
class Tags:
    category: str
    confidence: float  # 0..1
    scores: dict[str, float]  # every category's share, adds up to 1
    embedding: list[float]  # 512 numbers, length 1 (cosine-ready)


def on_white(img: Image.Image) -> Image.Image:
    """CLIP was trained on normal photos: put a cut-out on a white background."""
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB")


class Tagger:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None,
                 revision: str | None = MODEL_REVISION) -> None:
        import torch  # imported here so the prompts and helpers can be tested without torch
        from transformers import CLIPModel, CLIPProcessor

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_id, revision=revision).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id, revision=revision)
        self.categories = list(CATEGORY_PROMPTS)
        self.text = self._category_vectors()

    def _category_vectors(self):
        """One averaged, normalised text vector per category, computed once at start-up."""
        import torch

        vectors = []
        for cat in self.categories:
            prompts = [f"a photo of {p}" for p in CATEGORY_PROMPTS[cat]]
            inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                # text encoder -> projection (works on old and new transformers versions)
                pooled = self.model.text_model(input_ids=inputs["input_ids"],
                                               attention_mask=inputs["attention_mask"]).pooler_output
                t = self.model.text_projection(pooled)
            t = t / t.norm(dim=-1, keepdim=True)
            mean = t.mean(0)
            vectors.append(mean / mean.norm())
        return torch.stack(vectors)  # (categories, 512)

    def tag(self, img: Image.Image) -> Tags:
        import torch

        inputs = self.processor(images=on_white(img), return_tensors="pt").to(self.device)
        with torch.no_grad():
            pooled = self.model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
            v = self.model.visual_projection(pooled)[0]
        v = v / v.norm()
        with torch.no_grad():
            logits = self.model.logit_scale.exp() * (self.text @ v)
        probs = logits.softmax(0).cpu().tolist()
        scores = {c: round(p, 4) for c, p in zip(self.categories, probs)}
        best = max(scores, key=scores.get)
        return Tags(category=best, confidence=scores[best], scores=scores,
                    embedding=[round(x, 6) for x in v.cpu().tolist()])
