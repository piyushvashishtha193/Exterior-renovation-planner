"""Applies materials onto the photo.

Textures are generated in code and sized using the real-world scale, so a
2x1 ft tile looks the right size on the wall. The original photo's shading
is multiplied back in, which keeps shadows and lighting - the house still
looks like the same house.
"""
import cv2
import numpy as np

from core.regions import exclusive_masks


def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def _noise(shape, sigma, amp, rng):
    n = rng.normal(0, 1, shape[:2]).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigma)
    return n / (n.std() + 1e-6) * amp


def _stone(shape, base, ppf, rng):
    h, w = shape[:2]
    tex = np.zeros((h, w, 3), np.float32)
    ids = np.zeros((h, w), np.int32)
    y, n = 0, 0
    while y < h:
        ch = max(6, int(rng.uniform(0.35, 0.75) * ppf))
        x = -int(rng.uniform(0, 1) * ppf)
        while x < w:
            sw = max(8, int(rng.uniform(0.6, 1.6) * ppf))
            n += 1
            ids[y:y + ch, max(x, 0):x + sw] = n
            tex[y:y + ch, max(x, 0):x + sw] = base * rng.uniform(0.8, 1.15)
            x += sw
        y += ch
    tex += _noise(shape, 1.5, 5, rng)[..., None]
    joint = np.zeros((h, w), bool)          # mortar where neighbouring stones meet
    joint[1:, :] |= ids[1:, :] != ids[:-1, :]
    joint[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    joint = cv2.dilate(joint.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    tex[joint] = base * 0.55
    return tex


def _tiles(shape, base, ppf, rng, tw=2.0, th=1.0):
    h, w = shape[:2]
    tex = np.zeros((h, w, 3), np.float32)
    pw, ph = max(6, int(tw * ppf)), max(4, int(th * ppf))
    for y in range(0, h, ph):
        for x in range(0, w, pw):
            tex[y:y + ph, x:x + pw] = base * rng.uniform(0.93, 1.06)
    grout = base * 0.5 + 110   # light grout lines
    for g in range(2):
        tex[np.arange(g, h, ph), :] = grout
        tex[:, np.arange(g, w, pw)] = grout
    return tex + _noise(shape, 0.8, 4, rng)[..., None]


def _panel(shape, base, ppf, rng):
    h, w = shape[:2]
    bw = max(6, int(0.5 * ppf))
    xs = np.arange(w)
    yy = np.arange(h)[:, None]
    grain = 12 * np.sin(yy / 3.0 + rng.uniform(0, 6) + (xs // bw)[None, :] * 1.7)
    tex = base[None, None, :] + grain[..., None] * 0.6
    tex[:, xs % bw < 2] = base * 0.4
    return tex


def _bond(shape, base, ppf, rng, w_ft, h_ft, joint, vary, shift=0.5, jw=0.08):
    """Running-bond pattern (bricks, slabs): rows offset by `shift` of a unit."""
    h, w = shape[:2]
    pw, ph = max(6, int(w_ft * ppf)), max(3, int(h_ft * ppf))
    tex = np.zeros((h, w, 3), np.float32)
    for row, y in enumerate(range(0, h, ph)):
        off = int(pw * shift) if row % 2 else 0
        for x in range(-off, w, pw):
            tex[y:y + ph, max(x, 0):x + pw] = base * rng.uniform(1 - vary, 1 + vary)
        tex[y:y + max(1, int(ph * jw)), :] = joint
        for x in range(-off, w, pw):
            if x >= 0:
                tex[y:y + ph, x:x + max(1, int(pw * jw * ph / pw))] = joint
    return tex


def make_texture(kind, shape, color, ppf, seed=0, pw=None, ph=None):
    """Returns (texture, alpha) both full-image sized. pw/ph = pattern size in ft."""
    rng = np.random.default_rng(seed)
    h, w = shape[:2]
    base = hex_rgb(color)
    alpha = np.full((h, w), 0.92, np.float32)

    if kind == "paint":
        tex = np.broadcast_to(base, (h, w, 3)).copy()
    elif kind == "texture":
        tex = base + _noise(shape, 1.0, 7, rng)[..., None] + _noise(shape, 4, 3, rng)[..., None]
    elif kind == "stone":
        tex = _stone(shape, base, ppf, rng)
    elif kind == "tiles":
        tex = _tiles(shape, base, ppf, rng, pw or 2.0, ph or 1.0)
    elif kind == "brick":
        tex = _bond(shape, base, ppf, rng, pw or 0.75, ph or 0.25, np.array([205, 198, 186], np.float32), 0.14)
        tex += _noise(shape, 0.8, 6, rng)[..., None]
    elif kind == "slab":
        tex = _bond(shape, base, ppf, rng, pw or 2, ph or 2, base * 0.8, 0.04, shift=0, jw=0.015)
        tex += _noise(shape, 0.7, 9, rng)[..., None] + _noise(shape, 6, 3, rng)[..., None]   # granite speckle
    elif kind == "concrete":
        tex = base + _noise(shape, 1.5, 4, rng)[..., None] + _noise(shape, 14, 3, rng)[..., None]
    elif kind == "acp":
        tex = np.broadcast_to(base, (h, w, 3)).copy() + _noise(shape, 30, 3, rng)[..., None]
        gx, gy = max(8, int((pw or 4) * ppf)), max(8, int((ph or 2) * ppf))
        tex[:, np.arange(w) % gx < 2] = base * 0.45
        tex[np.arange(h) % gy < 2, :] = base * 0.45
    elif kind == "planks":
        bh = max(4, int((ph or 0.5) * ppf))
        yy = np.arange(h)[:, None]
        grain = 10 * np.sin(np.arange(w)[None, :] / 5.0 + (yy // bh) * 2.3) * np.sin(yy / 2.0)
        tex = base[None, None, :] + grain[..., None] * 0.5
        for i, y in enumerate(range(0, h, bh)):
            tex[y:y + bh] *= rng.uniform(0.88, 1.1)
        tex[np.arange(h) % bh < 2, :] = base * 0.4
    elif kind == "louvers":
        bh = max(4, int((ph or 0.4) * ppf))
        y = (np.arange(h) % bh) / bh
        shade = np.where(y < 0.7, 1.0 - 0.35 * y, 0.35)            # slat lit from above, dark gap below
        tex = base[None, None, :] * (1.4 * shade[:, None, None]) * np.ones((1, w, 1))
    elif kind == "panel":
        tex = _panel(shape, base, ppf, rng)
    elif kind == "glass_railing":
        tex = np.broadcast_to(base, (h, w, 3)).copy()
        alpha[:] = 0.40
        posts = (np.arange(w) % max(8, int(4 * ppf))) < 3
        tex[:, posts] = (60, 60, 60)
        alpha[:, posts] = 0.95
    elif kind == "metal_railing":
        tex = np.broadcast_to(base, (h, w, 3)).copy()
        bars = (np.arange(w) % max(4, int(0.35 * ppf))) < max(2, int(0.05 * ppf))
        alpha[:] = 0.0
        alpha[:, bars] = 0.95
    else:
        raise ValueError(kind)
    return tex.clip(0, 255), alpha


def _windows(img, m, color, ppf):
    """New windows: a frame in the chosen colour around each window, a mullion and transom,
    and the old glass kept underneath a light sky reflection. Returns (picture, alpha)."""
    base = hex_rgb(color)
    out = img.astype(np.float32).copy()
    alpha = np.zeros(m.shape, np.float32)
    # grow the selection a little so the old frame's outer edge is covered too
    m = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        x0, y0, bw, bh, area = stats[i]
        if area < 150:
            continue
        comp = lab == i
        t = max(3, int(0.22 * ppf))
        yy, xx = np.nonzero(comp)
        fy = (yy - y0) / max(bh - 1, 1)
        sky = np.array([212, 226, 236], np.float32) * (1 - fy[:, None]) + np.array([128, 156, 178], np.float32) * fy[:, None]
        out[yy, xx] = out[yy, xx] * 0.5 + sky * 0.5
        frame = ((xx - x0 < t) | (x0 + bw - 1 - xx < t) | (yy - y0 < t) | (y0 + bh - 1 - yy < t)
                 | (np.abs(xx - (x0 + bw / 2)) < t * 0.35) | (np.abs(yy - (y0 + bh * 0.35)) < t * 0.35))
        shade = (1.06 - 0.12 * fy[frame])[:, None]
        out[yy[frame], xx[frame]] = base * shade
        alpha[yy, xx] = 0.95
    return out, alpha


def _clear_old_railing(img, m, ppf):
    """The photo with the old railing's bars taken out inside the mask. Bars are thin lines darker
    or lighter than what is behind them; they are found with a morphological filter and filled in
    from the background around them."""
    ys, xs = np.nonzero(m)
    pad = int(ppf)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    part, inside = img[y0:y1, x0:x1], m[y0:y1, x0:x1]
    gray = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)
    # Bars cover less than half of any small area, so the local median is what is behind them:
    # whichever way the photo differs from it the most tells whether the bars are dark or light.
    diff = (gray.astype(np.int32) - cv2.medianBlur(gray, max(5, int(ppf) | 1))) * inside
    dark = -diff[diff < 0].sum() >= diff[diff > 0].sum()
    k = max(5, int(0.3 * ppf) | 1)             # wider than a bar
    thin = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT if dark else cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8)) * inside
    bars = cv2.dilate((thin > 22).astype(np.uint8), np.ones((5, 5), np.uint8))
    out = img.copy()
    if 0 < bars.sum() < 0.85 * inside.sum():   # otherwise there is no background left to fill from
        out[y0:y1, x0:x1] = cv2.inpaint(part, bars, 5, cv2.INPAINT_TELEA)
    return out


def _on_wall(plane, m, ppf, draw):
    """Draws on the flattened wall and lays the result back into the photo, so tiles get smaller with
    distance and window frames follow the wall. draw(shape, ppf, flatten) -> (picture, alpha)."""
    H, W = m.shape
    outline = np.vstack(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])[:, 0]
    p = plane.points(outline)
    (x0, y0), (x1, y1) = p.min(0) - 0.5, p.max(0) + 0.5
    ppf = min(1.5 * ppf, 2400 / max(x1 - x0, y1 - y0))                  # a little sharper than the photo
    shape = int((y1 - y0) * ppf) + 1, int((x1 - x0) * ppf) + 1
    to_feet = np.diag([plane.ft_per_unit, plane.ft_per_unit, 1]) @ plane.matrix
    back = np.linalg.inv(to_feet) @ np.array([[1 / ppf, 0, x0], [0, 1 / ppf, y0], [0, 0, 1]])        # wall -> photo

    def flatten(a):
        return cv2.warpPerspective(a, back, shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    tex, a = draw(shape, ppf, flatten)
    return (cv2.warpPerspective(tex.astype(np.float32), back, (W, H), flags=cv2.INTER_LINEAR),
            cv2.warpPerspective(a.astype(np.float32), back, (W, H), flags=cv2.INTER_LINEAR))


def apply_design(img, regions, masks, catalog, ppf, plane=None):
    """plane: the wall's position when the photo was taken at an angle (see plane.py)."""
    # A new railing replaces the old one: take the old bars out of the photo, let the wall and
    # windows behind run on underneath in their new materials, and draw the new railing last.
    rails = [r for r in regions if r["part"] == "Railing" and masks[r["id"]].any()
             and r.get("material") in catalog.index]
    if rails:
        img = _clear_old_railing(img, np.any([masks[r["id"]] for r in rails], axis=0), ppf)
        ids = {r["id"] for r in rails}
        masks = {**masks, **exclusive_masks([r for r in regions if r["id"] not in ids])}
        regions = [r for r in regions if r["id"] not in ids] + rails

    out = img.astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sig = max(img.shape[:2]) / 120

    # Parts with the same material and colour are treated as one surface: one texture (so the
    # pattern runs on across the join) and one brightness reference (so a wall marked as a
    # sunny part and a shaded part keeps its shade instead of both being lifted to the same level).
    groups = {}
    for r in regions:
        mat = r.get("material")
        if mat and mat != "Keep original" and masks[r["id"]].any():
            key = (mat, r.get("color") or catalog.loc[mat, "color"])
            groups.setdefault(key, []).append(r)

    for (mat, color), regs in groups.items():
        m = np.zeros(img.shape[:2], bool)
        for r in regs:
            m |= masks[r["id"]]
        row = catalog.loc[mat]
        pw = row.get("pattern_w") if row.get("pattern_w") == row.get("pattern_w") else None
        ph = row.get("pattern_h") if row.get("pattern_h") == row.get("pattern_h") else None
        angled = plane is not None and plane.angled and not plane.too_far(m)
        if row["render"] == "window":
            if angled:
                res, a = _on_wall(plane, m, ppf, lambda shape, k, flatten: _windows(
                    flatten(img), flatten(m.astype(np.uint8)) > 0, color, k))
            else:
                res, a = _windows(img, m, color, ppf)
            a = cv2.GaussianBlur(a, (3, 3), 0)[..., None]
            out = out * (1 - a) + res * a
            continue
        seed = sum(map(ord, mat + color))
        if angled:
            tex, a = _on_wall(plane, m, ppf, lambda shape, k, flatten: make_texture(
                row["render"], shape, color, k, seed=seed, pw=pw, ph=ph))
        else:
            tex, a = make_texture(row["render"], img.shape, color, ppf, seed=seed, pw=pw, ph=ph)

        # Keep the photo's light and shadow, not its old surface texture: the broad lighting
        # (sun, shade, shadows of plants) comes from a blurred copy made only from this
        # surface's own pixels, so dark neighbours like windows don't leave halos; old fine
        # detail such as brick joints is kept only faintly, the way a new finish covers it.
        mf = m.astype(np.float32)
        smooth = cv2.GaussianBlur(gray * mf, (0, 0), sig) / (cv2.GaussianBlur(mf, (0, 0), sig) + 1e-6)
        ref = np.percentile(gray[m], 60)
        light = np.clip(smooth / (ref + 1e-6), 0.5, 1.3)
        light = np.where(light > 1, 1 + (light - 1) * 0.5, light)   # soften highlights so light colours don't burn out
        detail = np.clip(gray / (smooth + 1e-6), 0.7, 1.3) ** 0.25
        res = tex * (light * detail)[..., None]

        soft = cv2.GaussianBlur(mf, (5, 5), 0)
        a = (a * soft)[..., None]
        out = out * (1 - a) + res * a
    return out.clip(0, 255).astype(np.uint8)


def swatch(row, color=None, size=96, ppf=30):
    """Small sample of a material for the pickers and the guide."""
    color = color or row["color"]
    if row["render"] == "window":
        img = np.full((size, size, 3), 150, np.uint8)
        m = np.zeros((size, size), bool)
        m[8:-8, 8:-8] = True
        tex, a = _windows(img, m, color, ppf)
    else:
        img = np.full((size, size, 3), (196, 206, 214), np.uint8)      # sky-ish, seen through railings
        val = lambda k: row[k] if row[k] == row[k] else None           # NaN -> None
        if "railing" in row["render"]:
            ppf = 18                                                   # zoom out so posts and bars show
        tex, a = make_texture(row["render"], img.shape, color, ppf, seed=1, pw=val("pattern_w"), ph=val("pattern_h"))
    a = a[..., None]
    return (img * (1 - a) + tex * a).clip(0, 255).astype(np.uint8)
