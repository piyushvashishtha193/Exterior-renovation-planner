from pathlib import Path

import numpy as np
import pytest

from core import estimate
from core.regions import exclusive_masks, new_region

CAT = estimate.load_catalog(Path(__file__).parent.parent / "data" / "materials.csv")


def test_paint_quantity_and_cost():
    # 500 sqft, 5% wastage, 2 coats, 50 sqft/L -> 525*2/50 = 21 L
    qty, mat, lab = estimate.line_item(500, CAT.loc["Exterior emulsion paint"])
    assert qty == 21
    assert mat == 21 * 380
    assert lab == 500 * 18


def test_tiles_round_up():
    # 101 sqft +10% = 111.1 sqft / 2 sqft per tile = 55.55 -> 56 tiles
    qty, _, _ = estimate.line_item(101, CAT.loc["Exterior wall tiles (2x1 ft)"])
    assert qty == 56


def test_scale_from_door():
    # door 7 ft tall spans 140 px -> 0.05 ft/px
    assert estimate.scale_from_reference((10, 10), (10, 150), 7) == pytest.approx(0.05)


def test_window_cut_out_of_wall():
    wall = np.zeros((100, 100), bool); wall[:, :] = True
    win = np.zeros((100, 100), bool); win[10:30, 10:30] = True
    regions = [new_region("Main wall", wall, "manual"), new_region("Window", win, "manual")]
    m = exclusive_masks(regions)
    assert m[regions[0]["id"]].sum() == 10000 - 400


def test_railing_measured_by_length():
    rail = np.zeros((100, 200), bool); rail[50:60, 20:120] = True
    area, length = estimate.measure(rail, 0.1)
    assert length == pytest.approx(10.0)
    assert area == pytest.approx(1000 * 0.01)


def test_estimate_skips_keep_original():
    wall = np.ones((50, 50), bool)
    r = new_region("Main wall", wall, "manual")
    est = estimate.build_estimate([r], exclusive_masks([r]), {r["id"]: "Main wall 1"}, CAT, 0.1)
    assert est.empty


def test_project_roundtrip():
    from core import project
    img = (np.random.default_rng(1).random((60, 90, 3)) * 255).astype(np.uint8)
    wall = np.zeros((60, 90), bool); wall[5:50, 3:77] = True
    r = new_region("Main wall", wall, "manual"); r["material"] = "Texture finish"; r["color"] = "#aabbcc"
    cat = CAT.copy(); cat.loc["Texture finish", "material_rate"] = 111
    data = project.save(img, [r], [(1, 2), (1, 40)], 7.0, cat, {"Option 1": {r["id"]: ("Texture finish", "#aabbcc")}})
    p = project.load(data)
    assert (p["img"] == img).all()
    assert (p["regions"][0]["mask"] == wall).all() and p["regions"][0]["material"] == "Texture finish"
    assert p["catalog"].loc["Texture finish", "material_rate"] == 111
    assert p["ref"] == [(1, 2), (1, 40)] and p["designs"]["Option 1"][r["id"]] == ("Texture finish", "#aabbcc")


def test_measure_table_wrap_and_override():
    wall = np.zeros((100, 100), bool); wall[:50, :] = True
    pil = np.zeros((100, 100), bool); pil[50:, :10] = True
    rail = np.zeros((100, 100), bool); rail[60:70, 20:80] = True
    regs = [new_region("Main wall", wall, "m"), new_region("Pillar", pil, "m"), new_region("Railing", rail, "m")]
    masks = exclusive_masks(regs)
    names = {r["id"]: r["part"] for r in regs}
    t, eff = estimate.measure_table(regs, masks, names, 0.1, wrap={regs[1]["id"]},
                                    overrides={regs[0]["id"]: 120.0, regs[2]["id"]: 9.0})
    assert eff[regs[0]["id"]][0] == 120.0                       # user's measurement wins
    assert eff[regs[1]["id"]][0] == pytest.approx(500 * 0.01 * 4)  # pillar, all 4 sides
    assert eff[regs[2]["id"]][1] == 9.0                         # railing length override
    assert len(t) == 3


def test_window_stays_on_top_even_if_marked_first():
    win = np.zeros((100, 100), bool); win[10:30, 10:30] = True
    wall = np.ones((100, 100), bool)
    regions = [new_region("Window", win, "manual"), new_region("Main wall", wall, "manual")]
    m = exclusive_masks(regions)
    assert m[regions[0]["id"]].sum() == 400
    assert m[regions[1]["id"]].sum() == 10000 - 400
