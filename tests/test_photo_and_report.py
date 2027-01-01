"""Reading photos, drawing materials and the PDF."""
import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from core import estimate, quality, render, report
from core.regions import exclusive_masks, label_counts, load_example, new_region, snap_box

ROOT = Path(__file__).parent.parent
CAT = estimate.load_catalog(ROOT / "data" / "materials.csv")


def test_phone_photo_is_turned_upright():
    im = Image.fromarray(np.zeros((600, 900, 3), np.uint8))
    exif = im.getexif()
    exif[0x0112] = 6                      # "rotate me 90 degrees", how phones store upright photos
    f = io.BytesIO()
    im.save(f, "JPEG", exif=exif)
    assert quality.read_photo(io.BytesIO(f.getvalue())).shape[:2] == (900, 600)


def test_damaged_photo_is_refused_not_crashed():
    assert quality.read_photo(io.BytesIO(b"this is not a photo")) is None


@pytest.fixture(scope="module")
def example():
    img = quality.read_photo(ROOT / "samples" / "indian-house.jpg")
    regions, ref, ref_ft = load_example(ROOT / "samples" / "indian-house.json", img.shape)
    masks, names = exclusive_masks(regions), label_counts(regions)
    fpp = estimate.scale_from_reference(*ref, ref_ft)
    table, eff = estimate.measure_table(regions, masks, names, fpp)
    return {"img": img, "regions": regions, "masks": masks, "names": names, "fpp": fpp, "table": table, "eff": eff,
            "after": render.apply_design(img, regions, masks, CAT, 1 / fpp)}


def test_example_materials_exist_and_suit_their_part(example):
    for r in example["regions"]:
        assert example["masks"][r["id"]].any()
        assert r["material"] == estimate.KEEP or r["material"] in estimate.suitable(CAT, r["part"])
    assert estimate.scale_problem(example["regions"], example["fpp"]) is None


def test_design_changes_only_the_marked_parts(example):
    # a new window frame and soft edges may reach a few pixels outside the marked area
    marked = np.any([r["mask"] for r in example["regions"] if r["material"] != estimate.KEEP], axis=0)
    outside = ~cv2.dilate(marked.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    assert (example["after"][outside] == example["img"][outside]).all()


@pytest.mark.parametrize("wall, bar, gap", [(200, 30, 16), (200, 30, 30), (90, 240, 16), (90, 240, 30)])
def test_new_railing_replaces_the_old_bars(wall, bar, gap):
    img = np.full((300, 600, 3), wall, np.uint8)
    for y in range(110, 190, gap):        # dark bars on a light wall and the other way round, close and far apart
        img[y:y + 5, 50:550] = bar
    rail = np.zeros((300, 600), bool)
    rail[100:200, 50:550] = True
    r = new_region("Railing", rail, "manual")
    r["material"] = "Toughened glass railing"
    out = render.apply_design(img, [r], exclusive_masks([r]), CAT, 40)
    between_posts = out[106:194, 70:155].astype(int)
    assert between_posts.max(axis=0).max() - between_posts.min(axis=0).min() < 40      # even: no bars show through


@pytest.mark.parametrize("material", list(CAT.index))
def test_every_material_has_a_swatch(material):
    assert render.swatch(CAT.loc[material]).shape == (96, 96, 3)


@pytest.mark.parametrize("title", ["Sharma house – front ₹", "घर का काम", "x" * 200])
def test_pdf_survives_any_title(example, title):
    e = example
    p = estimate.price(e["regions"], e["names"], CAT, e["eff"])
    pdf = report.build_pdf(e["img"], e["after"], p, estimate.summary(p["est"]), "door", title,
                           e["table"].drop(columns=["id"]))
    assert pdf.startswith(b"%PDF")


def test_title_check_only_flags_letters_the_pdf_cannot_print():
    assert report.prints_fully("Sharma house – ₹5 lakh")
    assert not report.prints_fully("घर का काम")


@pytest.mark.parametrize("part, box", [("Window", (300, 530, 485, 722)), ("Pillar", (553, 655, 652, 900)),
                                       ("Gate", (626, 678, 1052, 894))])
def test_loose_box_snaps_to_the_real_edges(example, part, box):
    x0, y0, x1, y1 = box
    drawn = np.zeros(example["img"].shape[:2], bool)
    drawn[y0:y1, x0:x1] = True
    true = np.any([r["mask"] for r in example["regions"] if r["part"] == part], axis=0) & drawn
    match = lambda m: (m & true).sum() / (m | true).sum()
    snapped = snap_box(example["img"], box, part)
    assert match(snapped) > 0.85 and match(snapped) > match(drawn)


def test_snap_gives_up_when_there_is_nothing_to_find():
    plain = np.full((400, 600, 3), 180, np.uint8)
    for box in ((100, 100, 300, 300), (0, 0, 600, 400), (10, 10, 14, 200)):     # inside, whole photo, a sliver
        assert snap_box(plain, box, "Window") is None


def test_report_table_handles_every_mix_of_columns(example):
    e = example
    p = estimate.price(e["regions"], e["names"], CAT, e["eff"])
    pillar = next(r["id"] for r in e["regions"] if r["part"] == "Pillar")
    for wrap, own in ((set(), {}), ({pillar}, {}), ({pillar}, {e["regions"][0]["id"]: 120.0})):
        table, _ = estimate.measure_table(e["regions"], e["masks"], e["names"], e["fpp"], wrap, own)
        for t in (table, table[table["Region"] != "Railing 1"]):
            pdf = report.build_pdf(e["img"], e["after"], p, estimate.summary(p["est"]), "door", "Test", t.drop(columns=["id"]))
            assert pdf.startswith(b"%PDF")
