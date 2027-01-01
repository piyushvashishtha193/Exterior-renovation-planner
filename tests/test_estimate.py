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


def rect(x0, y0, x1, y1, shape=(600, 800)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_railings_on_two_floors_are_added_up():
    both = rect(100, 100, 500, 140) | rect(100, 400, 500, 440)
    assert estimate.measure(both, 0.1)[1] == pytest.approx(80.0)


def test_railing_gaps():
    posts = rect(100, 100, 200, 140) | rect(210, 100, 300, 140)          # 1 ft gap: same railing
    apart = rect(100, 100, 200, 140) | rect(400, 100, 500, 140)          # 20 ft gap: two balconies
    assert estimate.measure(posts, 0.1)[1] == pytest.approx(20.0)
    assert estimate.measure(apart, 0.1)[1] == pytest.approx(20.0)
    assert estimate.measure(rect(0, 0, 0, 0), 0.1) == (0.0, 0.0)


def test_scale_needs_two_separate_points():
    assert estimate.scale_from_reference((50, 50), (50, 50), 7) is None
    assert estimate.scale_from_reference((50, 50), (52, 50), 7) is None


def test_indian_digit_grouping():
    assert [estimate.inr(v) for v in (0, 999, 1000, 100000, 1234567.4, 123456789, -45000)] == [
        "0", "999", "1,000", "1,00,000", "12,34,567", "12,34,56,789", "-45,000"]


def priced_wall(extras=None, material="Exterior emulsion paint"):
    # 100 x 100 px at 0.5 ft per px = 2500 sqft
    r = new_region("Main wall", rect(0, 0, 100, 100), "manual")
    r["material"] = material
    names = {r["id"]: "Main wall 1"}
    _, eff = estimate.measure_table([r], exclusive_masks([r]), names, 0.5)
    return r, names, eff, estimate.price([r], names, CAT, eff, extras)


def test_extras_are_off_until_switched_on_and_stack_in_order():
    extras = estimate.load_extras(Path(__file__).parent.parent / "data" / "extras.csv")
    base = priced_wall(extras)[3]
    assert base["extras"] == [] and base["total"] == base["material"] + base["labour"]

    for name, rate in (("Primer", 8), ("Transport", 5000), ("Contingency", 10), ("GST", 18)):
        extras[name].update(on=True, rate=rate)
    p = priced_wall(extras)[3]
    before_percent = base["total"] + 2500 * 8 + 5000
    contingency = round(before_percent * 0.10)
    gst = round((before_percent + contingency) * 0.18)
    assert [c for _, _, c in p["extras"]] == [20000, 5000, contingency, gst]
    assert p["total"] == before_percent + contingency + gst


def test_primer_only_goes_under_paint_and_texture():
    extras = {"Primer": {"on": True, "rate": 8, "basis": "paint_area", "note": ""}}
    assert priced_wall(extras, "Natural stone cladding")[3]["extras"] == []


def test_range_follows_the_scale_but_not_the_users_own_measurement():
    r, names, eff, p = priced_wall()
    lo, hi = estimate.price_range([r], names, CAT, eff, None, 0.07)
    assert lo < p["total"] < hi
    assert hi / p["total"] == pytest.approx(1.07 ** 2, abs=0.01)
    assert estimate.price_range([r], names, CAT, eff, None, 0.07, {r["id"]: 2500.0}) == (p["total"], p["total"])


def test_scale_problem_spots_impossible_windows():
    win = new_region("Window", rect(0, 0, 40, 40), "manual")
    assert estimate.scale_problem([win], 0.1) is None                    # 4 ft tall
    assert estimate.scale_problem([win], 0.5) == ("windows", 20.0)


def test_project_keeps_extras_and_opens_files_without_them():
    import json
    from core import project
    img = np.zeros((60, 90, 3), np.uint8)
    extras = {"GST": {"on": True, "rate": 12.0, "basis": "percent", "note": ""}}
    data = project.save(img, [], [], 4.0, CAT, {}, ref_kind="Window (4 ft)", extras=extras)
    p = project.load(data)
    assert p["ref_kind"] == "Window (4 ft)" and p["extras"] == {"GST": {"on": True, "rate": 12.0}}

    import io
    z = dict(np.load(io.BytesIO(data)))
    meta = json.loads(str(z["meta"]))
    del meta["extras"], meta["ref_kind"]                                  # as saved by the first version
    buf = io.BytesIO()
    np.savez_compressed(buf, **{**z, "meta": np.array(json.dumps(meta))})
    old = project.load(buf.getvalue())
    assert old["ref_kind"] is None and old["extras"] == {}
