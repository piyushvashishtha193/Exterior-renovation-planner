"""Area -> quantity -> cost.

area_sqft    = pixels in region x (ft per px)^2; at an angle each pixel has its own size (plane.py)
length_rft   = horizontal run of the region x ft per px, added up floor by floor   (railings)
gross        = net x (1 + wastage%)
purchase qty = ceil(gross x coats / coverage per unit)
material     = purchase qty x material rate
labour       = net x labour rate        (labour is paid on actual work, not wastage)
extras       = scaffolding, primer, repair, transport, contingency, GST - each one optional
"""
import math

import cv2
import numpy as np
import pandas as pd

from core.plane import as_plane

MIN_REF_PX = 8         # two scale clicks closer than this are a mis-click, not a door
BRIDGE_FT = 2.0        # a railing is taken as continuous across gaps smaller than this
KEEP = "Keep original"
MONEY = ["Material cost", "Labour cost", "Total"]


def load_catalog(path):
    return pd.read_csv(path).set_index("material")


def load_extras(path):
    """{name: {"on", "rate", "basis", "note"}}, everything switched off to begin with."""
    return {r["extra"]: {"on": False, "rate": float(r["rate"]), "basis": r["basis"], "note": r["note"]}
            for _, r in pd.read_csv(path).iterrows()}


def inr(v):
    """Rupees with Indian digit grouping: 1234567 -> 12,34,567."""
    n = int(round(abs(v)))
    s = str(n)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while head:
            parts.insert(0, head[-2:])
            head = head[:-2]
        s = ",".join(parts + [tail])
    return ("-" if v < 0 and n else "") + s


def qty_text(qty, unit):
    """2 sheet -> 2 sheets; kg, sqft and rft stay as they are."""
    return f"{qty:,} {unit}" + ("s" if qty != 1 and unit in ("litre", "sheet", "tile") else "")


def suitable(catalog, part):
    return [m for m, row in catalog.iterrows() if part in row["applies_to"].split("|")]


def scale_from_reference(p1, p2, real_ft, plane=None):
    """ft per px, or None when the two points are too close together to mean anything. With the
    wall's plane given, the distance is taken along the wall instead of across the photo."""
    if math.dist(p1, p2) < MIN_REF_PX or not real_ft:
        return None
    if plane is not None:
        p1, p2 = plane.scaled(1.0).points([p1, p2])
    return real_ft / math.dist(p1, p2)


def _extents(mask, plane):
    """[(x0, y0, x1, y1, pixels)] of each separate piece, in feet on the wall."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2:
        return []
    x, y, sqft = plane.maps()
    out = []
    for i in range(1, n):
        x0, y0, w, h, px = stats[i]
        box = np.s_[y0:y0 + h, x0:x0 + w]
        m = lab[box] == i
        px_ft = math.sqrt(sqft[box][m].mean())                # positions are pixel centres: add half a pixel each side
        xs, ys = x[box][m], y[box][m]
        out.append((xs.min() - px_ft / 2, ys.min() - px_ft / 2, xs.max() + px_ft / 2, ys.max() + px_ft / 2, px))
    return out


def run_length(mask, scale):
    """Running feet of a railing. Pieces on different floors are added up; on one floor small gaps
    are bridged (posts, a plant in front) but the space between two separate balconies is not."""
    pieces = _extents(mask, as_plane(scale, mask.shape))
    total = sum(p[4] for p in pieces)
    floors = []                                   # [top, bottom, [(x0, x1), ...]]
    for x0, y0, x1, y1, px in sorted(pieces, key=lambda p: p[1]):
        if px < 0.01 * total:
            continue
        for f in floors:
            if y0 < f[1] and y1 > f[0]:           # shares some height with this floor
                f[0], f[1] = min(f[0], y0), max(f[1], y1)
                f[2].append((x0, x1))
                break
        else:
            floors.append([y0, y1, [(x0, x1)]])
    ft = 0.0
    for _, _, spans in floors:
        start = end = None
        for x0, x1 in sorted(spans):
            if end is not None and x0 - end <= BRIDGE_FT:
                end = max(end, x1)
            else:
                ft += (end - start) if end is not None else 0
                start, end = x0, x1
        ft += end - start
    return float(ft)


def measure(mask, scale):
    """(sqft, running ft). scale: ft per px, or a Plane for a wall photographed at an angle."""
    plane = as_plane(scale, mask.shape)
    return float(plane.maps()[2][mask].sum()), run_length(mask, plane)


def piece_heights(mask, scale, min_px=0):
    """Height of each separate piece (one part can hold several windows or pillars)."""
    return [float(y1 - y0) for _, y0, _, y1, px in _extents(mask, as_plane(scale, mask.shape)) if px > min_px]


def scale_problem(regions, scale):
    """Windows and doors have a known height range, so a wrong scale shows at once. Windows are
    preferred because a door is often partly hidden behind a gate. Returns (what, height) or None."""
    def heights(part):
        return [h for r in regions if r["part"] == part for h in piece_heights(r["mask"], scale, 150)]
    wins, doors = heights("Window"), heights("Door")
    hs, (lo, hi), what = (wins, (2, 8), "windows") if wins else (doors, (5.5, 9), "the door")
    if hs and not lo <= float(np.median(hs)) <= hi:
        return what, float(np.median(hs))
    return None


def measure_table(regions, masks, names, scale, wrap=None, overrides=None):
    """Area of every marked surface, whether or not a material is picked yet.

    wrap: region ids of pillars to count on all 4 sides (a square pillar shows one face in a
    photo, so the total is 4x the visible face). overrides: region id -> the user's own
    measurement (sqft, or running ft for railings), which then replaces the photo estimate.
    Returns the table and {region id: (area_sqft, length_ft)} to use for costing.
    """
    wrap, overrides = wrap or set(), overrides or {}
    rows, effective = [], {}
    if regions:
        scale = as_plane(scale, regions[0]["mask"].shape)
    for r in regions:
        area, length = measure(masks[r["id"]], scale)
        height = max(piece_heights(masks[r["id"]], scale), default=0)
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
        if not mat or mat == KEEP or mat not in catalog.index:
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
    s = est.groupby("Category")[MONEY].sum().reset_index()
    total = pd.DataFrame([{"Category": "GRAND TOTAL", **s[MONEY].sum()}])
    return pd.concat([s, total], ignore_index=True)


def extra_lines(est, extras):
    """[(name, how it was worked out, cost)] for the extras that are switched on.

    Rates per sqft go on the area being worked on (primer only where paint or texture goes);
    percentages go on everything above them, so contingency comes before GST in the file.
    """
    if est.empty:
        return []
    area = est["Measure unit"] == "sqft"
    sqft = {"area": est.loc[area, "Measured"].sum(),
            "paint_area": est.loc[area & est["Category"].isin(["Paint", "Texture"]), "Measured"].sum()}
    running, out = float(est["Total"].sum()), []
    for name, x in (extras or {}).items():
        if not x["on"] or not x["rate"]:
            continue
        if x["basis"] == "percent":
            cost, how = running * x["rate"] / 100, f'{x["rate"]:g}%'
        elif x["basis"] == "fixed":
            cost, how = x["rate"], "fixed amount"
        else:
            cost, how = sqft[x["basis"]] * x["rate"], f'{sqft[x["basis"]]:,.0f} sqft x Rs. {x["rate"]:g}'
        if cost:
            out.append((name, how, round(cost)))
            running += cost
    return out


def price(regions, names, catalog, effective, extras=None):
    """The whole estimate for one design: line items, extras and totals."""
    est = build_estimate(regions, None, names, catalog, None, effective)
    lines = extra_lines(est, extras)
    mat, lab = (int(est[c].sum()) if not est.empty else 0 for c in MONEY[:2])
    extra = sum(c for _, _, c in lines)
    return {"est": est, "extras": lines, "material": mat, "labour": lab, "extra": extra,
            "total": mat + lab + extra}


def price_range(regions, names, catalog, effective, extras, tolerance, overrides=None):
    """(low, high) total if the reference is really `tolerance` shorter or longer than assumed.
    Lengths move with it and areas with its square; the user's own measurements don't move."""
    out = []
    for f in (1 - tolerance, 1 + tolerance):
        eff = {}
        for r in regions:
            area, length = effective[r["id"]]
            own, rail = r["id"] in (overrides or {}), r["part"] == "Railing"
            eff[r["id"]] = (area if own and not rail else area * f * f, length if own and rail else length * f)
        out.append(price(regions, names, catalog, eff, extras)["total"])
    return tuple(out)
