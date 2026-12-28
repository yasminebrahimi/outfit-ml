from PIL import Image, ImageDraw

from outfit_ml.colours import main_colours
from outfit_ml.tagger import CATEGORY_PROMPTS, on_white

API_CATEGORIES = {"outerwear", "top", "bottom", "dress", "shoes", "bag", "accessory"}


def cutout(colour, size=200, box=(40, 40, 160, 160)):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))  # transparent background
    ImageDraw.Draw(img).rectangle(box, fill=colour + (255,))
    return img


def test_single_colour_item():
    cols = main_colours(cutout((20, 20, 20)))
    assert cols[0].name == "black" and cols[0].share > 0.9


def test_background_is_ignored():
    # a beige item on a transparent background must not come out "white" or "black"
    assert [c.name for c in main_colours(cutout((220, 198, 168)))] == ["beige"]


def test_two_colour_item_biggest_first():
    img = cutout((240, 170, 190))  # pink
    ImageDraw.Draw(img).rectangle((40, 130, 160, 160), fill=(30, 40, 80, 255))  # navy strip, ~25%
    names = [c.name for c in main_colours(img)]
    assert names[0] == "pink" and "navy" in names


def test_empty_cutout():
    assert main_colours(Image.new("RGBA", (50, 50), (0, 0, 0, 0))) == []


def test_categories_match_the_api():
    assert set(CATEGORY_PROMPTS) == API_CATEGORIES


def test_on_white_fills_transparency():
    assert on_white(Image.new("RGBA", (4, 4), (0, 0, 0, 0))).getpixel((0, 0)) == (255, 255, 255)
