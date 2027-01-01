"""Finds plants and cars that stand in front of the houses in the training photos.

    python train/occluders.py --data path/to/facades        (needs requirements-ai.txt, about 10 minutes)

The CMP labels ignore them: where a tree hides a window, the label still says "window". A model
trained on that learns that leaves are windows, and it did: it marked a tree on the first house it was
tried on. CLIPSeg, which knows what "a tree" looks like, marks them so data.read can correct the labels.
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from core import detect, smart  # noqa: E402

THINGS = ["a tree", "a car"]          # "green plants" also found dark shutters
SMALLEST = 0.01                       # of the photo; smaller finds were mostly lamps and shadows


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--only", nargs="*", help="just these photos")
    a = a.parse_args()
    from transformers import AutoTokenizer
    model, _ = detect.load()
    words = AutoTokenizer.from_pretrained(detect.MODEL, revision=detect.REVISION, local_files_only=True)(
        THINGS, padding=True, return_tensors="pt").to(smart.device())
    with torch.inference_mode():
        phrases = model.clip.get_text_features(**words)
        phrases = phrases if torch.is_tensor(phrases) else phrases.pooler_output
    photos = a.only or sorted(glob.glob(os.path.join(a.data, "**", "*.jpg"), recursive=True))
    for i, p in enumerate(photos):
        target = p[:-4] + ".hidden.npy"
        if os.path.exists(target) and not a.only:
            continue
        img = cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        score = 1 / (1 + np.exp(-detect._look(model, phrases, img).max(0)))          # 352 x 352 is plenty
        _, pieces, stats, _ = cv2.connectedComponentsWithStats((score > 0.3).astype(np.uint8))
        big = stats[:, cv2.CC_STAT_AREA] >= SMALLEST * score.size
        big[0] = False                                                               # 0 is "nothing found"
        np.save(target, (score * big[pieces] * 255).astype(np.uint8))
        if i % 50 == 0:
            print(i, "of", len(photos), flush=True)


if __name__ == "__main__":
    main()
