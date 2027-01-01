"""Outlines parts with SAM 2.1 (tiny), an AI model that finds the object under a click or inside a box.

Optional: it needs torch and transformers (requirements-ai.txt) and a 156 MB model that is downloaded
once and then works offline. Without them the app falls back to regions.snap_box and magic_select.
Runs on a normal processor: about 2 s to read a photo, then 0.1 s per click or box.
"""
from importlib.util import find_spec

import cv2
import numpy as np

from core.regions import SOLID

MODEL = "facebook/sam2.1-hiera-tiny"
REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"      # the exact version this was measured with
FILES = ["config.json", "model.safetensors"]
SIZE_MB = 156
WHOLE_HOUSE = 0.4                                          # a click never means this much of the photo
SIDE = 1024                                                # the model always looks at a square of this size
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def status(model=MODEL, revision=REVISION, files=FILES):
    """"ready", "missing" (can be downloaded) or "off" (torch or transformers is not installed)."""
    if not (find_spec("torch") and find_spec("transformers") and find_spec("huggingface_hub")):
        return "off"
    from huggingface_hub import try_to_load_from_cache
    have = [try_to_load_from_cache(model, f, revision=revision) for f in files]
    return "ready" if all(isinstance(h, str) for h in have) else "missing"


def download(model=MODEL, revision=REVISION, files=FILES):
    from huggingface_hub import snapshot_download
    snapshot_download(model, revision=revision, allow_patterns=files, token=False)


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load():
    from transformers import Sam2Model
    from transformers.utils import logging
    logging.set_verbosity_error()          # it warns that this is the video checkpoint; the image part is the same
    return Sam2Model.from_pretrained(MODEL, revision=REVISION, local_files_only=True).eval().to(device())


def read(model, img):
    """What the model sees in the photo. Slow part, needed once per photo."""
    import torch
    x = (cv2.resize(img, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - MEAN) / STD
    with torch.inference_mode():
        return model.get_image_embeddings(torch.from_numpy(x).permute(2, 0, 1)[None].to(model.device))


def _ask(model, seen, shape, **prompt):
    import torch
    with torch.inference_mode():
        prompt = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in prompt.items()}
        out = model(image_embeddings=seen, **prompt)
        masks = torch.nn.functional.interpolate(out.pred_masks[0].float(), size=shape[:2], mode="bilinear",
                                                align_corners=False)[0].cpu()
    return masks.numpy() > 0, out.iou_scores[0, 0].cpu().numpy()


def _tidy(m, part):
    """Drop crumbs; parts without real holes (a railing, a window) are filled in."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n < 2:
        return np.zeros(m.shape, bool)
    area = stats[:, cv2.CC_STAT_AREA]
    m = np.isin(lab, [i for i in range(1, n) if area[i] >= 0.05 * area[1:].max()]).astype(np.uint8)
    if part in SOLID:
        cv2.drawContours(m, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1)
    return m > 0


def _scale(shape):
    return np.array([SIDE / shape[1], SIDE / shape[0]], np.float32)


def from_box(model, seen, shape, box, part):
    """The part inside a loosely drawn box (x0, y0, x1, y1), or None if nothing was found."""
    import torch
    b = (np.array(box, np.float32).reshape(2, 2) * _scale(shape)).reshape(1, 1, 4)
    m = _tidy(_ask(model, seen, shape, input_boxes=torch.from_numpy(b), multimask_output=False)[0][0], part)
    return m if m.any() else None


def from_click(model, seen, shape, point, part):
    """A click can mean a pane, the window or the whole wall. Returns up to three selections from
    small to large, and which of them the model finds the most likely."""
    import torch
    p = (np.array(point, np.float32) * _scale(shape)).reshape(1, 1, 1, 2)
    masks, scores = _ask(model, seen, shape, input_points=torch.from_numpy(p),
                         input_labels=torch.ones((1, 1, 1), dtype=torch.long), multimask_output=True)
    found = [(m, s) for m, s in ((_tidy(m, part), s) for m, s in zip(masks, scores)) if m.any()]
    found = [t for t in found if t[0].mean() <= WHOLE_HOUSE] or found
    found.sort(key=lambda t: t[0].sum())
    return [m for m, _ in found], int(np.argmax([s for _, s in found])) if found else 0
