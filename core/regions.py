import json
import uuid
from pathlib import Path

import cv2
import numpy as np

PART_TYPES = ["Main wall", "Window", "Door", "Balcony", "Pillar",
              "Parapet", "Gate", "Railing", "Roof edge"]
OPENINGS = {"Window", "Door"}   # never painted/clad, deducted from surfaces

PART_COLORS = {
    "Main wall": (230, 120, 40), "Window": (40, 140, 230), "Door": (150, 60, 200),
    "Balcony": (230, 200, 40), "Pillar": (40, 200, 120), "Parapet": (230, 60, 110),
    "Gate": (120, 120, 120), "Railing": (20, 220, 220), "Roof edge": (160, 100, 40),
}


def new_region(part, mask, source):
    return {"id": uuid.uuid4().hex[:6], "part": part, "mask": mask.astype(bool),
            "source": source, "material": "Keep original", "color": None}


def polygon_mask(points, shape):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.array(points, np.int32)], 1)
    return m.astype(bool)


def load_example(path, shape):
    """Ready-marked parts for a sample photo, from a JSON file of outlines (points in the photo's
    original pixels). Returns (regions, ref, ref_ft) at the working size `shape`."""
    ex = json.loads(Path(path).read_text(encoding="utf-8"))
    s = shape[1] / ex["width"]
    scaled = lambda pts: [(x * s, y * s) for x, y in pts]
    regions = []
    for p in ex["parts"]:
        mask = np.zeros(shape[:2], bool)
        for outline in p["outlines"]:
            mask |= polygon_mask(scaled(outline), shape)
        for hole in p.get("holes", []):
            mask &= ~polygon_mask(scaled(hole), shape)
        regions.append({**new_region(p["part"], mask, "example"),
                        "material": p.get("material", "Keep original"), "color": p.get("color")})
    return regions, scaled(ex["ref"]), ex["ref_ft"]


# Which part wins where two overlap: doors and windows sit on top of walls, and railings and
# gates (which stand in front of the house) on top of everything,
# whatever order they were marked in. Within the same kind, the later one wins.
PRIORITY = ["Main wall", "Parapet", "Roof edge", "Balcony", "Pillar", "Door", "Window", "Railing", "Gate"]


def exclusive_masks(regions):
    """Each pixel belongs to at most one region, so a window marked over a wall is
    automatically cut out of the wall."""
    out = {}
    if not regions:
        return out
    ranked = sorted(enumerate(regions), key=lambda t: (PRIORITY.index(t[1]["part"]), t[0]))
    taken = np.zeros_like(regions[0]["mask"])
    for _, r in reversed(ranked):
        out[r["id"]] = r["mask"] & ~taken
        taken |= r["mask"]
    return out


def label_counts(regions):
    names, seen = {}, {}
    for r in regions:
        seen[r["part"]] = seen.get(r["part"], 0) + 1
        names[r["id"]] = f'{r["part"]} {seen[r["part"]]}'
    return names


def overlay(img, regions, masks, alpha=0.45, names=None):
    out = img.astype(np.float32)
    for r in regions:
        m = masks[r["id"]]
        c = np.array(PART_COLORS[r["part"]], np.float32)
        out[m] = out[m] * (1 - alpha) + c * alpha
    out = out.astype(np.uint8)
    for r in regions:
        cnts, _ = cv2.findContours(masks[r["id"]].astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, PART_COLORS[r["part"]], 2)
    if names:   # label each region at the centre of its biggest piece - the "map" of the facade
        scale = max(img.shape[1] / 1400, 0.4)
        for r in regions:
            cnts, _ = cv2.findContours(masks[r["id"]].astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            # label at the most "inside" point of the region, so it never lands on a hole like a door
            dist = cv2.distanceTransform(masks[r["id"]].astype(np.uint8), cv2.DIST_L2, 5)
            if dist.max() < 4:
                continue
            y, x = np.unravel_index(dist.argmax(), dist.shape)
            text = names[r["id"]]
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            x = int(min(max(x - tw // 2, 2), img.shape[1] - tw - 6))
            y = int(min(max(y, th + 6), img.shape[0] - 4))
            cv2.rectangle(out, (x - 4, y - th - 5), (x + tw + 4, y + 5), (255, 255, 255), -1)
            cv2.rectangle(out, (x - 4, y - th - 5), (x + tw + 4, y + 5), PART_COLORS[r["part"]], 1)
            cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 1, cv2.LINE_AA)
    return out


def magic_select(img, point, tolerance=22):
    """Magic-wand selection: the connected area around the click with a similar colour.

    Works on textured surfaces too (brick, stone): the photo is blurred so the texture
    averages out, colours are compared in LAB, and mortar lines are closed up. On a
    textured surface (brick, stone) brightness counts for less, so the shaded part of the same
    wall is still picked; on smooth painted parts brightness is what tells cream from taupe.
    Small holes are filled; big holes such as windows inside a wall are kept.
    """
    h, w = img.shape[:2]
    x, y = int(round(point[0])), int(round(point[1]))
    x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
    lab = cv2.cvtColor(cv2.blur(img, (7, 7)), cv2.COLOR_RGB2LAB).astype(np.float32)
    r = 10
    seed = lab[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].reshape(-1, 3).mean(0)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    texture = gray[max(y - 12, 0):y + 13, max(x - 12, 0):x + 13].std()
    wl = 0.35 if texture > 20 else 1.0     # brick/stone: ignore light & shade; smooth paint: brightness matters
    d = np.sqrt((wl * (lab[..., 0] - seed[0])) ** 2 + (lab[..., 1] - seed[1]) ** 2 + (lab[..., 2] - seed[2]) ** 2)
    m = cv2.morphologyEx((d < tolerance).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, comp = cv2.connectedComponents(m, connectivity=4)
    if comp[y, x] == 0:
        return np.zeros((h, w), bool)
    m = ((comp == comp[y, x]) * 255).astype(np.uint8)

    # fill holes smaller than 3% of the region (texture, nails, handles)
    area = int((m > 0).sum())
    n, lab_, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(m), connectivity=4)
    for i in range(1, n):
        x0, y0, bw, bh, a = stats[i]
        touches_edge = x0 == 0 or y0 == 0 or x0 + bw == w or y0 + bh == h
        if not touches_edge and a < 0.03 * area:
            m[lab_ == i] = 255
    return m > 0


# Parts with four straight sides, and parts that are at least solid without real holes.
FOUR_SIDED = {"Window", "Door", "Gate", "Railing", "Pillar"}
SOLID = FOUR_SIDED | {"Parapet", "Balcony", "Roof edge"}


def _side(t, v):
    """Line v = k * t + c through most of the points; a sill or railing sticking out doesn't bend it."""
    half = len(t) // 2
    k = np.median((v[half:half * 2] - v[:half]) / (t[half:half * 2] - t[:half]))
    return k, np.median(v - k * t)


def _four_sides(m):
    """Mask -> the same shape with four straight sides (they may lean, as in a photo taken at an
    angle). None if the shape isn't really four-sided."""
    rows, cols = np.nonzero(m.any(axis=1))[0], np.nonzero(m.any(axis=0))[0]
    if len(rows) < 12 or len(cols) < 12:
        return None
    rows, cols = (x[len(x) // 10: -(len(x) // 10) or None] for x in (rows, cols))      # corners are ragged
    left, right = _side(rows, m[rows].argmax(1)), _side(rows, m.shape[1] - 1 - m[rows, ::-1].argmax(1))
    top, bottom = _side(cols, m[:, cols].argmax(0)), _side(cols, m.shape[0] - 1 - m[::-1, cols].argmax(0))
    corners = []
    for (ky, cy), (kx, cx) in ((top, left), (top, right), (bottom, right), (bottom, left)):
        y = (ky * cx + cy) / (1 - kx * ky)                         # where x = kx*y + cx meets y = ky*x + cy
        corners.append((kx * y + cx, y))
    out = cv2.fillConvexPoly(np.zeros(m.shape, np.uint8), np.round(corners).astype(np.int32), 1)
    both, either = (out & m).sum(), (out | m).sum()
    return out if both > 0.6 * either else None


def snap_box(img, box, part):
    """The object inside a loosely drawn box (x0, y0, x1, y1), following its real edges.

    GrabCut learns the colours outside the box and takes away whatever inside looks like them.
    Returns None when nothing clear stands out, so the caller can fall back to the plain box.
    """
    H, W = img.shape[:2]
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(round(box[2])), W), min(int(round(box[3])), H)
    w, h = x1 - x0, y1 - y0
    if w < 8 or h < 8:
        return None
    mx, my = max(30, int(0.35 * w)), max(30, int(0.35 * h))        # some surroundings to learn from
    a, b, c, d = max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, W), min(y1 + my, H)
    s = min(1, 360 / max(c - a, d - b))                            # small copy: fast, and ignores fine texture
    small = cv2.resize(img[b:d, a:c], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    grab = np.zeros(small.shape[:2], np.uint8)
    rect = [int(v * s) for v in (x0 - a, y0 - b, w, h)]
    cv2.setRNGSeed(1)                                              # same box, same answer
    try:
        cv2.grabCut(small, grab, rect, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:                                              # e.g. the box covers the whole photo
        return None
    m = np.isin(grab, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    biggest = stats[1:, cv2.CC_STAT_AREA].max()                    # drop crumbs
    m = np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.15 * biggest]).astype(np.uint8)
    shape = _four_sides(m) if part in FOUR_SIDED else None
    if shape is None and part in SOLID:
        outline = np.vstack(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
        shape = cv2.fillConvexPoly(np.zeros_like(m), cv2.convexHull(outline), 1)
    m = m if shape is None else shape
    out = np.zeros((H, W), bool)
    out[b:d, a:c] = cv2.resize(m, (c - a, d - b), interpolation=cv2.INTER_NEAREST) > 0
    inside = np.zeros((H, W), bool)
    inside[y0:y1, x0:x1] = True
    out &= inside
    return out if out.sum() > 0.35 * w * h else None
