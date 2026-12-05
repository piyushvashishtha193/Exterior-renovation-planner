"""Area -> quantity -> cost.

area_sqft    = pixels in region x (ft per px)^2
length_rft   = horizontal extent of region x ft per px   (railings)
gross        = net x (1 + wastage%)
purchase qty = ceil(gross x coats / coverage per unit)
material     = purchase qty x material rate
labour       = net x labour rate        (labour is paid on actual work, not wastage)
"""
import math

import cv2
import numpy as np
import pandas as pd


def load_catalog(path):
    return pd.read_csv(path).set_index("material")


def suitable(catalog, part):
    return [m for m, row in catalog.iterrows() if part in row["applies_to"].split("|")]


def scale_from_reference(p1, p2, real_ft):
    px = math.dist(p1, p2)
    return real_ft / px if px > 0 else None


def measure(mask, ft_per_px):
    area = float(mask.sum()) * ft_per_px ** 2
    cols = np.where(mask.any(axis=0))[0]
    length = (cols.max() - cols.min() + 1) * ft_per_px if len(cols) else 0.0
    return area, length


def measure_table(regions, masks, names, ft_per_px, wrap=None, overrides=None):
    """Area of every marked surface (5.5), whether or not a material is picked yet.

    wrap: region ids of pillars to count on all 4 sides (a square pillar shows one face in a
    photo, so the total is 4x the visible face). overrides: region id -> the user's own
    measurement (sqft, or running ft for railings), which then replaces the photo estimate.
    Returns the table and {region id: (area_sqft, length_ft)} to use for costing.
    """
    wrap, overrides = wrap or set(), overrides or {}
    rows, effective = [], {}
    for r in regions:
        area, length = measure(masks[r["id"]], ft_per_px)
        # height of the tallest piece (one part can hold several windows or pillars)
        n, _, stats, _ = cv2.connectedComponentsWithStats(masks[r["id"]].astype(np.uint8))
        height = max((stats[i][3] for i in range(1, n)), default=0) * ft_per_px
        is_rail = r["part"] == "Railing"
        if r["part"] == "Pillar" and r["id"] in wrap:
            area *= 4
        ov = overrides.get(r["id"])
        if ov:
            if is_rail:
                length = ov
            else:
                area = ov
        effective[r["id"]] = (area, length)
        rows.append({"id": r["id"], "Region": names[r["id"]], "Area (sqft)": round(area, 1),
                     "Length (ft)": round(length, 1) if is_rail else float("nan"),
                     "Height (ft)": round(height, 1),
                     "All 4 sides": r["id"] in wrap,
                     "Your measurement": ov if ov else float("nan")})
    cols = ["id", "Region", "Area (sqft)", "Length (ft)", "Height (ft)", "All 4 sides", "Your measurement"]
    return pd.DataFrame(rows, columns=cols), effective


def line_item(net, row):
    gross = net * (1 + row["wastage_pct"] / 100)
    qty = math.ceil(gross * row["coats"] / row["coverage_per_unit"] - 1e-9)
    mat_cost = qty * row["material_rate"]
    lab_cost = net * row["labour_rate"]
    return qty, mat_cost, lab_cost


def build_estimate(regions, masks, names, catalog, ft_per_px, effective=None):
    rows = []
    for r in regions:
        mat = r.get("material")
        if not mat or mat == "Keep original" or mat not in catalog.index:
            continue
        row = catalog.loc[mat]
        area, length = effective[r["id"]] if effective else measure(masks[r["id"]], ft_per_px)
        net = length if row["measure"] == "length" else area
        qty, mc, lc = line_item(net, row)
        covers = qty * row["coverage_per_unit"] / row["coats"]
        rows.append({
            "Region": names[r["id"]], "Material": mat, "Category": row["category"],
            "Measured": round(net, 1), "Measure unit": "rft" if row["measure"] == "length" else "sqft",
            "Wastage %": row["wastage_pct"], "Qty to buy": qty, "Unit": row["unit"],
            "Covers": f'{covers:,.0f} {"rft" if row["measure"] == "length" else "sqft"}'
                      + (f' ({row["coats"]} coats)' if row["coats"] > 1 else ""),
            "Material cost": round(mc), "Labour cost": round(lc), "Total": round(mc + lc),
        })
    return pd.DataFrame(rows)


def summary(est):
    if est.empty:
        return est
    s = est.groupby("Category")[["Material cost", "Labour cost", "Total"]].sum().reset_index()
    total = pd.DataFrame([{"Category": "GRAND TOTAL", **s[["Material cost", "Labour cost", "Total"]].sum()}])
    return pd.concat([s, total], ignore_index=True)
