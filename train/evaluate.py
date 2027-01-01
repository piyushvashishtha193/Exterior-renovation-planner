"""Final score on the test photos, and how much that score can be trusted.

    python train/evaluate.py --data path/to/facades --weights path/to/best.pt

Run this once, when everything is decided. Choosing settings by the test score would turn the test
photos into training photos.
"""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CLASSES, Facades, split
from model import FacadeNet
from train import score


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--weights", required=True)
    a.add_argument("--size", type=int, default=512)
    a = a.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = FacadeNet(pretrained=False).to(device)
    net.load_state_dict(torch.load(a.weights, map_location=device, weights_only=True))
    photos = split(a.data)[2]
    iou, table = score(net, DataLoader(Facades(photos, a.size, False), 8), device)

    # With only 60 test photos the score depends on which 60: draw them again 500 times to see by how much.
    single = np.stack([score(net, [(x[None], y[None])], device)[1] for x, y in Facades(photos, a.size, False)])
    rng, draws = np.random.default_rng(0), []
    for _ in range(500):
        t = single[rng.integers(0, len(single), len(single))].sum(0)
        draws.append(t.diagonal() / (t.sum(0) + t.sum(1) - t.diagonal()))
    low, high = np.nanpercentile(draws, (2.5, 97.5), axis=0)
    mean_low, mean_high = np.nanpercentile(np.nanmean(draws, axis=1), (2.5, 97.5))

    print(f"{len(photos)} test photos")
    for c, v, lo, hi in zip(CLASSES, iou, low, high):
        print(f"  {c:11s} IoU {v:.3f}   ({lo:.2f} to {hi:.2f})")
    print(f"  {'mean':11s} IoU {iou.mean():.3f}   ({mean_low:.2f} to {mean_high:.2f})")
    print("\nwhat each class was taken for (rows: truth, % of its pixels)")
    print(" " * 12 + "".join(f"{c[:9]:>11s}" for c in CLASSES))
    for c, row in zip(CLASSES, table / table.sum(1, keepdims=True)):
        print(f"  {c:10s}" + "".join(f"{v:11.0%}" for v in row))


if __name__ == "__main__":
    main()
