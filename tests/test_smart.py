"""SAM 2 marking. The model tests are skipped where it isn't installed or downloaded."""
from pathlib import Path

import numpy as np
import pytest

from core import quality, smart
from core.regions import load_example

ROOT = Path(__file__).parent.parent
IMG = quality.read_photo(ROOT / "samples" / "indian-house.jpg")
REGIONS = load_example(ROOT / "samples" / "indian-house.json", IMG.shape)[0]
needs_model = pytest.mark.skipif(smart.status() != "ready", reason="SAM 2 is not installed or not downloaded")

LOOSE_BOXES = {"Window": (300, 530, 485, 722), "Pillar": (553, 655, 652, 900), "Gate": (626, 678, 1052, 894),
               "Railing": (488, 330, 1135, 445), "Parapet": (492, 28, 1120, 150)}


def inside(box):
    m = np.zeros(IMG.shape[:2], bool)
    m[box[1]:box[3], box[0]:box[2]] = True
    return m


def match(a, b):
    return (a & b).sum() / (a | b).sum()


@pytest.fixture(scope="module")
def sam():
    model = smart.load()
    return model, smart.read(model, IMG)


@needs_model
@pytest.mark.parametrize("part, box", LOOSE_BOXES.items())
def test_box_follows_the_part(sam, part, box):
    true = np.any([r["mask"] for r in REGIONS if r["part"] == part], axis=0) & inside(box)
    found = smart.from_box(*sam, IMG.shape, box, part)
    assert match(found, true) > 0.8 and match(found, true) > match(inside(box), true)


@needs_model
def test_click_offers_sizes_from_small_to_large(sam):
    masks, best = smart.from_click(*sam, IMG.shape, (740, 780), "Gate")
    sizes = [m.sum() for m in masks]
    assert 1 <= len(masks) <= 3 and sizes == sorted(sizes) and 0 <= best < len(masks)
    gate = next(r["mask"] for r in REGIONS if r["part"] == "Gate")
    assert max(match(m, gate) for m in masks) > 0.7
    assert max(m.mean() for m in masks) <= smart.WHOLE_HOUSE               # never the whole house


def test_status_is_off_without_the_libraries(monkeypatch):
    monkeypatch.setattr(smart, "find_spec", lambda name: None)
    assert smart.status() == "off"


def test_tidy_drops_crumbs_and_fills_solid_parts_only():
    m = inside((200, 200, 400, 400)) & ~inside((280, 280, 320, 320)) | inside((600, 600, 605, 605))
    assert smart._tidy(m, "Window").sum() == 200 * 200
    assert smart._tidy(m, "Main wall").sum() == 200 * 200 - 40 * 40
    assert not smart._tidy(np.zeros_like(m), "Window").any()
