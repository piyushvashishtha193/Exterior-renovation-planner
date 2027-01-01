"""Area -> quantity -> cost.

area_sqft    = pixels in region x (ft per px)^2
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


def scale_from_reference(p1, p2, real_ft):
    """ft per px, or None when the two points are too close together to mean anything."""
    px = math.dist(p1, p2)
    return real_ft / px if px >= MIN_REF_PX and real_ft else None


def run_length(mask, ft_per_px):
    """Running feet of a railing. Pieces on different floors are added up; on one floor small gaps
    are bridged (posts, a plant in front) but the space between two separate balconies is not."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    pieces = [stats[i] for i in range(1, n)]
    if not pieces:
        return 0.0
    total_px = sum(p[4] for p in pieces)
    pieces = sorted((p for p in pieces if p[4] >= 0.01 * total_px), key=lambda p: p[1])
    floors = []                                   # [top, bottom, [(x0, x1), ...]]
    for x, y, w, h, _ in pieces:
        for f in floors:
            if y < f[1] and y + h > f[0]:         # shares some height with this floor
                f[0], f[1] = min(f[0], y), max(f[1], y + h)
                f[2].append((x, x + w))
                break
        else:
            floors.append([y, y + h, [(x, x + w)]])
    bridge, px = BRIDGE_FT / ft_per_px, 0
    for _, _, spans in floors:
        start = end = None
        for x0, x1 in sorted(spans):
            if end is not None and x0 - end <= bridge:
                end = max(end, x1)
            else:
                px += (end - start) if end is not None else 0
                start, end = x0, x1
        px += end - start
    return float(px) * ft_per_px


def measure(mask, ft_per_px):
    return float(mask.sum()) * ft_per_px ** 2, run_length(mask, ft_per_px)


def piece_heights(mask, ft_per_px, min_px=0):
    """Height of each separate piece (one part can hold several windows or pillars)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [float(stats[i][3] * ft_per_px) for i in range(1, n) if stats[i][4] > min_px]


def scale_problem(regions, ft_per_px):
    """Windows and doors have a known height range, so a wrong scale shows at once. Windows are
    preferred because a door is often partly hidden behind a gate. Returns (what, height) or None."""
    def heights(part):
        return [h for r in regions if r["part"] == part for h in piece_heights(r["mask"], ft_per_px, 150)]
    wins, doors = heights("Window"), heights("Door")
    hs, (lo, hi), what = (wins, (2, 8), "windows") if wins else (doors, (5.5, 9), "the door")
    if hs and not lo <= float(np.median(hs)) <= hi:
        return what, float(np.median(hs))
    return None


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
        height = max(piece_heights(masks[r["id"]], ft_per_px), default=0)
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
