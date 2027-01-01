"""Finds the parts of a house without any clicks.

Three models share the work. Our own (facade.py) knows house fronts and finds windows, doors and where
the house ends. CLIPSeg takes a photo and a phrase ("a balcony railing") and finds what ours never
learned: gates, railings, tiled roofs. Both are vague about edges. SAM 2 draws exact outlines but has
no idea what anything is called. So the first two point and SAM 2 outlines; whatever is left of the
house is wall, split by colour so a feature panel becomes a part of its own.

On 100 real street photos this finds 81% of the labelled windows, CLIPSeg with SAM 2 found 53%
(docs/EVALUATION.md). CLIPSeg may be missing: then gates are recognised by their shape only.

The result is a first draft to review. Pillars, parapets and balcony slabs are not recognised; they
come out as wall and are marked by hand.
"""
import cv2
import numpy as np

from core import facade, smart

MODEL = "CIDAS/clipseg-rd64-refined"
REVISION = "999e0328d9e10b484360c477313983f9afdd7050"
FILES = ["config.json", "model.safetensors", "merges.txt", "vocab.json", "tokenizer_config.json",
         "special_tokens_map.json"]
SIZE_MB = 603
PHRASES = {"Window": ["a window"], "Door": ["a door of a house"], "Gate": ["a metal gate", "a garage door"],
           "Railing": ["a balcony railing"], "Roof edge": ["a tiled roof"], "house": ["a house"]}
SEEN = {"Window": 0.45, "Door": 0.5, "Gate": 0.6, "Railing": 0.6, "Roof edge": 0.6}     # weakest peak worth following up
LOOK = 352                       # the model sees small squares, so the photo is also read in overlapping pieces
PIECE = 0.72                     # their size, as a share of the photo's shorter side
AT_ONCE = 32                     # points given to SAM 2 together; all 200 at once took more than 4 GB
MIN_PART = 0.0015                # smaller finds are noise
SAME_COLOUR = 14                 # walls closer than this in LAB colour are one part
LAB = np.array([0.3, 1, 1], np.float32)        # brightness counts less: a shaded wall is still the same wall
MEAN, STD = np.array([0.481, 0.458, 0.408], np.float32), np.array([0.269, 0.261, 0.276], np.float32)


def status():
    """Like smart.status, for both models together."""
    both = {smart.status(), smart.status(MODEL, REVISION, FILES)}
    return "off" if "off" in both else "missing" if "missing" in both else "ready"


def download():
    smart.download()
    smart.download(MODEL, REVISION, FILES)


def load():
    """(model, encoded phrases). The phrases never change, so they are read once."""
    import torch
    from transformers import AutoTokenizer, CLIPSegForImageSegmentation
    model = CLIPSegForImageSegmentation.from_pretrained(MODEL, revision=REVISION, local_files_only=True).eval().to(smart.device())
    words = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)(
        [p for ps in PHRASES.values() for p in ps], padding=True, return_tensors="pt").to(smart.device())
    with torch.inference_mode():
        found = model.clip.get_text_features(**words)
    return model, found if torch.is_tensor(found) else found.pooler_output


def _look(model, phrases, img):
    """One score map per phrase. The photo is encoded once for all phrases, which is most of the work."""
    import torch
    x = (cv2.resize(img, (LOOK, LOOK), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - MEAN) / STD
    with torch.inference_mode():
        seen = model.clip.vision_model(pixel_values=torch.from_numpy(x).permute(2, 0, 1)[None].to(model.device),
                                       output_hidden_states=True, interpolate_pos_encoding=True).hidden_states
        layers = [seen[i + 1].expand(len(phrases), -1, -1) for i in model.extract_layers]
        return model.decoder(layers, phrases).logits.cpu().numpy()


def where(detector, img):
    """{part: how likely it is at every pixel, 0 to 1}"""
    model, phrases = detector
    H, W = img.shape[:2]
    s = int(min(H, W) * PIECE)
    views = [(0, 0, W, H)] + [(x, y, x + s, y + s) for y in sorted({0, H - s}) for x in sorted({0, (W - s) // 2, W - s})]
    total, weight = np.zeros((len(phrases), H, W), np.float32), np.zeros((H, W), np.float32)
    for k, (x0, y0, x1, y1) in enumerate(views):
        w = 1.5 if k == 0 else 1.0                             # the whole photo knows the context best
        for i, score in enumerate(_look(model, phrases, img[y0:y1, x0:x1])):
            total[i, y0:y1, x0:x1] += w * cv2.resize(score, (x1 - x0, y1 - y0))
        weight[y0:y1, x0:x1] += w
    p, out, i = 1 / (1 + np.exp(-total / weight)), {}, 0
    for part, ps in PHRASES.items():
        out[part], i = p[i:i + len(ps)].max(0), i + len(ps)
    return out


def _pieces(m, least):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return [(lab == i, stats[i][:4]) for i in range(1, n) if stats[i][4] >= least]


def _objects(sam, seen, shape, maps):
    """[(part, mask, score)] for windows, doors, gates, railings and the roof."""
    H, W = shape[:2]
    rivals = ("Window", "Door", "Gate")                        # these look alike: the best match wins each pixel
    best = np.argmax([maps[p] for p in rivals], axis=0)
    found = []
    for part, least in SEEN.items():
        p = maps[part]
        if p.max() < least:
            continue
        m = p > max(0.3, 0.5 * p.max())
        if part in rivals:
            m &= best == rivals.index(part)
        if part == "Gate":
            m &= maps["Railing"] < p                           # both are rows of metal bars
        if part == "Railing":                                  # one railing, even where a window shows through it
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, W // 6), np.uint8)) > 0
        for piece, (x, y, w, h) in _pieces(m, MIN_PART * H * W):
            pad = 0.06 * min(w, h)
            mask = smart.from_box(sam, seen, shape, (max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W - 1),
                                                     min(y + h + pad, H - 1)), part)
            if mask is None or (mask & piece).sum() < 0.35 * (mask | piece).sum():
                continue                                       # the outline is of something else
            name = "Gate" if part == "Door" and w > 1.3 * h else part            # a garage door
            found.append((name, mask, float(p[piece].max())))
    keep = []
    for f in sorted(found, key=lambda f: -f[2]):               # the same thing found twice: keep the surer one
        over = [(f[1] & g[1]).sum() / min(f[1].sum(), g[1].sum()) for g in keep
                if "Railing" not in (f[0], g[0])]              # a window behind a railing is fine
        if all(o < 0.5 for o in over):
            keep.append(f)
    return keep


def _walls(sam, seen, img, house, taken, reach=SAME_COLOUR):
    """What is left of the house, as one mask per wall colour, biggest first. Spots no outline was
    found for join the wall of their colour if it is within reach."""
    import torch
    H, W = img.shape[:2]
    free = (house > 0.5) & ~cv2.dilate(taken.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    deep = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
    step = W // 15
    points = [(x, y) for y in range(step // 2, H, step) for x in range(step // 2, W, step) if deep[y, x] > step * 0.2]
    if not points:
        return []
    p = torch.from_numpy((np.array(points, np.float32) * smart._scale(img.shape))[None, :, None]).to(sam.device)
    scores, logits = [], []
    with torch.inference_mode():
        for some in p.split(AT_ONCE, dim=1):
            out = sam(image_embeddings=seen, input_points=some, multimask_output=True,
                      input_labels=torch.ones(some.shape[:3], dtype=torch.long, device=p.device))
            scores.append(out.iou_scores[0].cpu().numpy())
            logits.append(out.pred_masks[0].float().cpu().numpy())
    scores, logits = np.concatenate(scores), np.concatenate(logits)
    small = logits > 0            # 256 x 256, enough to choose
    size = small.shape[-2:][::-1]
    h, t = cv2.resize(house, size), cv2.resize(taken.astype(np.float32), size) > 0.5
    choice = []
    for i, k in zip(*np.nonzero(scores > 0.6)):
        m = small[i, k]
        area = m.mean()
        if MIN_PART < area < smart.WHOLE_HOUSE and h[m].mean() > 0.55 and t[m].mean() < 0.15:
            choice.append((scores[i, k], i, k))
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 3), cv2.COLOR_RGB2LAB).astype(np.float32)
    left, groups = free.copy(), []
    for _, i, k in sorted(choice, reverse=True):
        m = cv2.resize(logits[i, k], (W, H)) > 0
        m &= left
        if m.sum() < MIN_PART * H * W:
            continue
        left &= ~m
        colour = np.median(lab[m], axis=0)
        near = min(groups, key=lambda g: np.linalg.norm((g[1] - colour) * LAB), default=None)
        if near is not None and np.linalg.norm((near[1] - colour) * LAB) < SAME_COLOUR:
            near[1] = (near[1] * near[0].sum() + colour * m.sum()) / (near[0].sum() + m.sum())
            near[0] = near[0] | m
        else:
            groups.append([m, colour])
    if not groups:
        return []
    # strips the points missed join the wall of their colour; then ragged edges are smoothed
    far = np.stack([np.linalg.norm((lab - g[1]) * LAB, axis=2) for g in groups])
    near, close = far.argmin(0), far.min(0) < reach
    k = max(3, W // 180) | 1
    walls = []
    for i, (m, _) in enumerate(groups):
        m = cv2.medianBlur((m | (left & close & (near == i))).astype(np.uint8), 2 * k + 1)
        m = np.any([p for p, _ in _pieces(m & ~taken, MIN_PART * H * W)] or [np.zeros((H, W), bool)], axis=0)
        if m.mean() > 4 * MIN_PART:
            walls.append(m)
    return sorted(walls, key=lambda w: -w.sum())[:4]


def _together(clip, window, door):
    """Windows and doors from our model and CLIPSeg. Ours finds more of them, so it decides, and where
    CLIPSeg agrees it counts for more. Two exceptions where CLIPSeg knows better: gates, which ours has
    never seen and takes for windows, and several openings side by side that ours ran into one."""
    gate = np.clip((clip["Gate"] - np.maximum(clip["Window"], clip["Door"])) / 0.3, 0, 1)
    out = {part: p * (0.55 + 0.45 * np.clip(clip[part] / 0.6, 0, 1)) * (1 - gate) for part, p in (("Window", window), ("Door", door))}
    least = MIN_PART * window.size
    apart = [p for part in ("Window", "Door") for p, _ in _pieces((clip[part] > 0.5) & (clip[part] == np.maximum(clip["Window"], clip["Door"])), least)]
    for whole, _ in _pieces(np.maximum(window, door) > 0.5, 2 * least):
        inside = [p for p in apart if (p & whole).sum() > 0.6 * p.sum()]
        if len(inside) > 1 and sum(p.sum() for p in inside) < 0.8 * whole.sum():
            for part in out:
                out[part] = np.where(whole, clip[part], out[part])
    return out


def _by_shape(part, m, house):
    """Our model has never seen a gate or garage: a wide opening down at the ground is one."""
    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
    bottom = np.nonzero((house > 0.5).any(axis=1))[0].max()
    low = y + h > bottom - 0.12 * m.shape[0]
    return "Gate" if part in ("Window", "Door") and low and w > 1.15 * h and m.mean() > 0.03 else part


def find(detector, sam, seen, img, ours=None):
    """[(part, mask)], walls first, ready to become regions. Empty if the photo shows no house.
    detector: from load(), or None without CLIPSeg. ours: from facade.load(), or None."""
    nothing = np.zeros(img.shape[:2], np.float32)
    maps = where(detector, img) if detector else {p: nothing for p in PHRASES}
    if ours:
        p = facade.where(ours, img)
        maps["house"] = 1 - p[facade.BACKGROUND]
        if detector:
            maps.update(_together(maps, p[facade.WINDOW], p[facade.DOOR]))
        else:
            maps.update({"Window": p[facade.WINDOW], "Door": p[facade.DOOR], "Railing": p[facade.BALCONY]})
    if (maps["house"] > 0.5).mean() < 0.02:
        return []
    things = _objects(sam, seen, img.shape, maps)
    if ours:
        things = [(_by_shape(part, m, maps["house"]) if not detector or maps["Gate"][m].mean() > 0.3 else part, m, sure)
                  for part, m, sure in things]
    taken = np.any([m for _, m, _ in things], axis=0) if things else np.zeros(img.shape[:2], bool)
    walls = _walls(sam, seen, img, maps["house"], taken, 4 * SAME_COLOUR if ours else SAME_COLOUR)
    order = list(PHRASES)
    return [("Main wall", w) for w in walls] + [(p, m) for p, m, _ in sorted(
        things, key=lambda t: (order.index(t[0]), np.nonzero(t[1].any(axis=0))[0][0]))]          # left to right


def door_height(found):
    """(top, bottom) of a door that is visible from top to bottom, to set the scale with. None if
    there is no door, or it is cut off by a gate or wall: half a door would double every size."""
    gates = [m for p, m in found if p == "Gate"]
    for m in sorted((m for p, m in found if p == "Door"), key=lambda m: -m.sum()):
        ys, xs = np.nonzero(m)
        w, h = np.ptp(np.percentile(xs, (2, 98))), np.ptp(ys) + 1
        x = int(np.median(xs))
        below = slice(ys.max() + 1, ys.max() + 2 + int(0.1 * h))
        if 1.7 < h / max(w, 1) < 3.2 and not any(g[below, x].any() for g in gates):
            column = np.nonzero(m[:, x])[0]
            return (float(x), float(column[0])), (float(x), float(column[-1]))
    return None
