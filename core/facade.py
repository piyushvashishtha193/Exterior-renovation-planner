"""Finds the parts of a house with our own small model (see train/), without PyTorch.

Used where the big models of detect.py are not available, above all on the hosted demo: 12 MB instead
of 760 MB, about a second instead of fifteen. It is less exact and knows fewer parts: there were no
gates or tiled roofs in its training photos. So openings are named partly by their shape, and every
outline is pulled to the real edges with GrabCut.
"""
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np

from core.regions import _four_sides, snap_box

MODEL = Path(__file__).parent.parent / "models" / "facade.onnx"
SIDE = 512
SURE = 0.55                      # an opening has to be at least this likely on average
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
BACKGROUND, WALL, WINDOW, DOOR, BALCONY, PILLAR = range(6)
LEAST = 0.0012                   # of the photo; smaller finds are noise


def status():
    return "ready" if MODEL.exists() and find_spec("onnxruntime") else "off"


def load():
    import onnxruntime
    return onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def _look(session, img):
    h, w = img.shape[:2]
    s = SIDE / max(h, w)
    nh, nw = round(h * s), round(w * s)
    x = np.zeros((SIDE, SIDE, 3), np.uint8)
    x[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = session.run(None, {"photo": ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]})[0][0]
    out = np.exp(out - out.max(0))
    return cv2.resize((out / out.sum(0))[:, :nh, :nw].transpose(1, 2, 0), (w, h)).transpose(2, 0, 1)


def where(session, img):
    """How likely each class is at every pixel, 0 to 1: array of 6 maps. Seen as it is and mirrored."""
    return (_look(session, img) + _look(session, img[:, ::-1])[:, :, ::-1]) / 2


def _body(m):
    """The main body of a find, without thin tails (a window that runs on into the railing beside it)."""
    ys, xs = np.nonzero(m)
    k = max(3, int(0.35 * min(np.ptp(ys), np.ptp(xs)))) | 1
    core = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(core)
    return lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax() if n > 1 else m


def _to_edges(img, m, part):
    """The same opening with straight sides on the real edges of the photo."""
    m = _body(m)
    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
    pad = max(4, 0.08 * min(w, h))
    snapped = snap_box(img, (x - pad, y - pad, x + w + pad, y + h + pad), part)
    if snapped is not None and (snapped & m).sum() > 0.65 * (snapped | m).sum():
        return snapped
    straight = _four_sides(m.astype(np.uint8))
    return m if straight is None else straight > 0


def find(session, img):
    """[(part, mask)], walls first. Empty if the photo shows no house."""
    H, W = img.shape[:2]
    p = where(session, img)
    best = p.argmax(0)
    house = best != BACKGROUND
    if house.mean() < 0.05:
        return []
    bottom = np.nonzero(house.any(axis=1))[0].max()
    found = []
    for cls in (WINDOW, DOOR, BALCONY, PILLAR):
        m = cv2.morphologyEx((best == cls).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < LEAST * H * W:
                continue
            piece = lab == i
            if p[cls][piece].mean() < SURE:
                continue
            part = {WINDOW: "Window", DOOR: "Door", BALCONY: "Balcony", PILLAR: "Pillar"}[cls]
            low = y + h > bottom - 0.12 * H
            if cls in (WINDOW, DOOR) and low and w > 1.15 * h and w * h > 0.03 * H * W:
                part = "Gate"                                      # wide, big and down at the ground: a gate or garage
            elif cls == WINDOW and low and h > 1.7 * w:
                part = "Door"
            found.append((part, _to_edges(img, piece, part) if part != "Balcony" else piece))
    taken = np.any([m for _, m in found], axis=0) if found else np.zeros((H, W), bool)

    # The wall's outer edge: sure where the model is sure, GrabCut decides in between.
    s = min(1, 480 / max(H, W))
    small = lambda a: cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    inside = small(1 - p[BACKGROUND])
    grab = np.where(inside > 0.5, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    grab[inside > 0.9], grab[inside < 0.1] = cv2.GC_FGD, cv2.GC_BGD
    if (grab == cv2.GC_BGD).any() and (grab == cv2.GC_FGD).any():
        cv2.setRNGSeed(1)
        cv2.grabCut(small(img), grab, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    wall = cv2.medianBlur(np.isin(grab, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8), 5)
    wall = (cv2.resize(wall, (W, H), interpolation=cv2.INTER_NEAREST) > 0) & ~taken
    order = ["Window", "Door", "Gate", "Balcony", "Pillar"]
    found.sort(key=lambda f: (order.index(f[0]), np.nonzero(f[1].any(axis=0))[0][0]))
    return ([("Main wall", wall)] if wall.mean() > 0.02 else []) + found
