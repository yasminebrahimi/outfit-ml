# outfit-ml

ML models for the outfit planner, served on Hugging Face Inference Endpoints.

| Model | Purpose | Status |
|---|---|---|
| 1. BiRefNet (`ZhengPeng7/BiRefNet`, MIT) | Background removal for clothing photos | ✅ this step |
| 2. FashionCLIP | Category tags + 512-d embedding | next |

## Layout
- `outfit_ml/background.py` — loads BiRefNet, predicts the mask
- `outfit_ml/postprocess.py` — edge softening, crop, square canvas, WebP (unit-tested)
- `handler.py` — the Hugging Face endpoint entry point
- `scripts/eval_bg.py` — run on your own photos and get a side-by-side review sheet
- `tests/` — `pytest`

## 1. Run locally
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements-dev.txt
    pytest
    # put test photos in samples/, then:
    python scripts/eval_bg.py samples/ out/
First run downloads the BiRefNet weights (~900 MB). On CPU expect a few seconds per image.

## 2. Judge the results (out/review.jpg)
Check: clean edges (sleeves, straps, knits), hanger / hand / bed removed,
nothing missing. Note failures; mirror selfies will keep the person.

## 3. Deploy to Hugging Face
1. Create a private **model** repo on the Hub, e.g. `yasminebrahimi/outfit-ml`.
2. Push this repo to it (`handler.py`, `outfit_ml/`, `requirements.txt` at the root).
3. Hub → Deploy → **Inference Endpoints**: GPU (T4 or L4 is enough), EU region,
   *Protected* security, enable **scale to zero**.
4. Test it:
       curl https://<endpoint>.endpoints.huggingface.cloud \
         -H "Authorization: Bearer $HF_TOKEN" -H "Content-Type: application/json" \
         -d "{\"inputs\": \"$(base64 -w0 shirt.jpg)\", \"parameters\": {\"task\": \"remove-bg\"}}"

## API contract (used by outfit-api)
Request:  `{"inputs": "<base64 image>", "parameters": {"task": "remove-bg", "size": 1024}}`
Response: `{"image": "<base64 webp>", "bbox": [x0,y0,x1,y1] | null, "coverage": 0.31,
            "warning": "no_item_found" | "item_too_small" | null, "model": "ZhengPeng7/BiRefNet"}`
