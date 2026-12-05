"""Finds the facade parts automatically after upload.

- SegFormer (ADE20K): walls, windows, doors, railings, pillars, gate/fence
- CLIPSeg (text-prompted): balconies and parapet walls, which ADE20K has no class for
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
    if os.environ.get("RENO_LIGHT"):       # skip the bigger model on low-memory hosting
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
        found["Roof edge"] = roof_edge(building)
        if "clip" in models:
            try:
                found.update(_clipseg(img, *models["clip"], building))
            except Exception:
                notes.append("balcony/parapet detection failed")
        else:
            notes.append("balcony/parapet model not loaded")

    regions = [new_region(part, found[part], "auto") for part in ORDER
               if part in found and found[part].mean() >= min_frac]
    return regions, notes
