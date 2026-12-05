"""Finds the facade parts automatically after upload.

- SegFormer (ADE20K): walls, windows, doors, railings, pillars, gate/fence
- Balconies and parapets (ADE20K has no class for them): by default from simple rules -
  the slab under a detected railing is a balcony, the top band of the building is the
  parapet. Setting RENO_FULL=1 uses CLIPSeg (text-prompted, ~600 MB extra download) instead.
- Roof edge: the top band of the building outline

Everything here is optional - without torch the app still works with manual marking.
Each step is wrapped separately, so if one model fails the others still give results.
"""
import os

import cv2
import numpy as np

from core.regions import new_region

SEGFORMER_ID = "nvidia/segformer-b2-finetuned-ade-512-512"
CLIPSEG_ID = "CIDAS/clipseg-rd64-refined"

# our part -> ADE20K label names
ADE_MAP = {
    "Main wall": ["wall", "building", "house"],
    "Pillar": ["column"],
    "Gate": ["fence"],
    "Railing": ["railing", "bannister"],
    "Door": ["door"],
    "Window": ["windowpane", "window"],
}
CLIP_PROMPTS = {"Balcony": "a balcony of a house", "Parapet": "parapet wall on the edge of a flat roof"}

# drawing order: later regions sit on top of earlier ones
ORDER = ["Main wall", "Parapet", "Roof edge", "Balcony", "Pillar", "Gate", "Railing", "Door", "Window"]


def available():
    try:
        import torch, transformers  # noqa: F401
        return True
    except ImportError:
        return False


def load_models():
    from transformers import (CLIPSegForImageSegmentation, CLIPSegProcessor,
                              SegformerForSemanticSegmentation, SegformerImageProcessor)
    models = {}
    try:
        models["seg"] = (SegformerImageProcessor.from_pretrained(SEGFORMER_ID),
                         SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_ID).eval())
    except Exception:
        pass
    if not os.environ.get("RENO_FULL"):    # CLIPSeg is a big download; the rules below are used instead
        return models
    try:
        models["clip"] = (CLIPSegProcessor.from_pretrained(CLIPSEG_ID),
                          CLIPSegForImageSegmentation.from_pretrained(CLIPSEG_ID).eval())
    except Exception:
        pass
    return models


def _ids_for(names, id2label):
    ids = []
    for i, label in id2label.items():
        tokens = {t.strip().lower() for t in label.replace(";", ",").split(",")}
        if tokens & set(names):
            ids.append(int(i))
    return ids


def _clean(mask, k=5):
    kernel = np.ones((k, k), np.uint8)
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    return m.astype(bool)


def _segformer(img, proc, model):
    import torch
    from PIL import Image
    inputs = proc(images=Image.fromarray(img), return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    logits = torch.nn.functional.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False)
    seg = logits.argmax(1)[0].numpy()
    out = {}
    for part, names in ADE_MAP.items():
        ids = _ids_for(names, model.config.id2label)
        if ids:
            out[part] = _clean(np.isin(seg, ids))
    return out


def _clipseg(img, proc, model, building, threshold=0.45):
    import torch
    from PIL import Image
    parts, prompts = list(CLIP_PROMPTS), list(CLIP_PROMPTS.values())
    pil = Image.fromarray(img)
    inputs = proc(text=prompts, images=[pil] * len(prompts), padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    if logits.ndim == 2:              # a single prompt comes back without the batch dim
        logits = logits[None]
    probs = torch.sigmoid(logits).numpy()
    near = cv2.dilate(building.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    out = {}
    for part, p in zip(parts, probs):
        p = cv2.resize(p, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        out[part] = _clean((p > threshold) & near, 7)
    return out


def roof_edge(building, thickness_frac=0.025):
    """Top band of the building: for each column, a few pixels down from its highest point."""
    h, w = building.shape
    t = max(4, int(h * thickness_frac))
    m = np.zeros_like(building)
    cols = np.where(building.any(axis=0))[0]
    if len(cols) == 0:
        return m
    top = building.argmax(axis=0)
    for x in cols:
        m[top[x]:top[x] + t, x] = building[top[x]:top[x] + t, x]
    return _clean(m, 3)


def balcony_from_railing(railing, building):
    """A balcony slab sits right under its railing: take a band below each railing piece."""
    h, w = railing.shape
    out = np.zeros_like(railing)
    n, _, stats, _ = cv2.connectedComponentsWithStats(railing.astype(np.uint8))
    for i in range(1, n):
        x0, y0, bw, bh, _ = stats[i]
        if bw < 0.05 * w:
            continue
        band = max(6, int(bh * 0.8))
        out[y0 + bh:min(y0 + bh + band, h), x0:x0 + bw] = True
    return out & building


def parapet_band(building, frac=0.06):
    """Parapet = the top band of the building, about 6% of its height."""
    rows = np.where(building.any(axis=1))[0]
    if len(rows) == 0:
        return np.zeros_like(building)
    band = max(6, int((rows.max() - rows.min()) * frac))
    m = np.zeros_like(building)
    top = building.argmax(axis=0)
    upper = rows.min() + 0.4 * (rows.max() - rows.min())     # skip low parts like a boundary wall
    for x in np.where(building.any(axis=0))[0]:
        if top[x] > upper:
            continue
        m[top[x]:top[x] + band, x] = building[top[x]:top[x] + band, x]
    return _clean(m, 3)


def split_openings(img, wall, keep_out):
    """Model masks for 'building' often cover the whole house, windows and gates included.
    Pixels much darker than the wall (glass, iron gates, railings) are taken out of the wall,
    and dark, roughly rectangular blobs become windows. Returns (wall, windows)."""
    if not wall.any():
        return wall, np.zeros_like(wall), np.zeros_like(wall)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), 2)
    dark = (gray < 0.55 * np.median(gray[wall])) & wall
    dark = _clean(dark, 5)
    wall = wall & ~cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    wins, gate = np.zeros_like(wall), np.zeros_like(wall)
    rows = np.where(wall.any(axis=1))[0]
    bottom = rows.max() if len(rows) else wall.shape[0]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    for i in range(1, n):
        x0, y0, bw, bh, a = stats[i]
        piece = lab == i
        if a < 0.002 * wall.size or a / (bw * bh) < 0.55 or (piece & keep_out).mean() > 0:
            continue                      # too small, too ragged (railing bars), or already a door/gate
        if y0 + bh >= bottom - 0.03 * wall.shape[0] and bw > 0.15 * wall.shape[1]:
            gate |= piece                 # wide and standing on the ground
        else:
            wins |= piece
    return wall, wins, gate


def detect(img, models, min_frac=0.003):
    """Returns (regions, notes). notes lists what could not be detected."""
    found, notes = {}, []
    if "seg" in models:
        try:
            found.update(_segformer(img, *models["seg"]))
        except Exception:
            notes.append("wall/window detection failed")
    else:
        notes.append("wall/window model not loaded")

    building = found.get("Main wall", np.zeros(img.shape[:2], bool))
    if building.any():
        keep_out = np.zeros_like(building)
        for p in ("Door", "Gate", "Railing", "Window"):
            if p in found:
                keep_out |= found[p]
        wall, wins, gate = split_openings(img, building & ~keep_out, keep_out)
        found["Main wall"] = wall
        found["Window"] = found.get("Window", np.zeros_like(building)) | wins
        found["Gate"] = found.get("Gate", np.zeros_like(building)) | gate
        found["Roof edge"] = roof_edge(building)
        clip_done = False
        if "clip" in models:
            try:
                found.update(_clipseg(img, *models["clip"], building))
                clip_done = True
            except Exception:
                pass
        if not clip_done:
            found["Parapet"] = parapet_band(building)
            if "Railing" in found:
                found["Balcony"] = balcony_from_railing(found["Railing"], building)

    regions = [new_region(part, found[part], "auto") for part in ORDER
               if part in found and found[part].mean() >= min_frac]
    return regions, notes
