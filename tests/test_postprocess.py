from PIL import Image

from outfit_ml.postprocess import apply_mask, tidy, to_webp


def make_cutout(w=400, h=300, box=(100, 50, 200, 250)):
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    img.paste((196, 154, 108, 255), box)
    return img


def test_tidy_is_square_and_sized():
    res = tidy(make_cutout(), size=512)
    assert res.image.size == (512, 512)
    assert res.image.mode == "RGBA"


def test_tidy_reports_bbox_in_original_coords():
    res = tidy(make_cutout(box=(100, 50, 200, 250)))
    assert res.bbox == (100, 50, 200, 250)


def test_tidy_centres_item_with_padding():
    res = tidy(make_cutout(box=(100, 50, 200, 250)), size=1000, pad=0.1)
    box = res.image.getchannel("A").getbbox()
    # item is 100x200 -> tall side fills 1/(1+0.2) of the canvas, centred
    left, top, right, bottom = box
    assert abs((left + right) / 2 - 500) <= 2
    assert abs((top + bottom) / 2 - 500) <= 2
    assert 820 <= bottom - top <= 860  # 833 + a few px of resampling at the edges
    assert top > 0 and bottom < 1000


def test_coverage():
    res = tidy(make_cutout(w=400, h=300, box=(100, 50, 200, 250)))
    assert abs(res.coverage - (100 * 200) / (400 * 300)) < 0.01


def test_empty_cutout():
    res = tidy(Image.new("RGBA", (50, 50), (0, 0, 0, 0)), size=256)
    assert res.bbox is None and res.coverage == 0.0
    assert res.image.size == (256, 256)


def test_apply_mask_resizes_mask_and_sets_alpha():
    photo = Image.new("RGB", (200, 100), (10, 20, 30))
    mask = Image.new("L", (100, 50), 0)
    mask.paste(255, (25, 0, 75, 50))
    out = apply_mask(photo, mask, feather=0)
    assert out.size == (200, 100)
    assert out.getpixel((100, 50))[3] == 255
    assert out.getpixel((5, 50))[3] == 0


def test_webp_roundtrip_keeps_transparency():
    data = to_webp(tidy(make_cutout(), size=256).image)
    img = Image.open(__import__("io").BytesIO(data))
    assert img.format == "WEBP" and img.mode == "RGBA"
    assert img.getpixel((0, 0))[3] == 0
