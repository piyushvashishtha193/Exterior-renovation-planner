"""Tests the marking on LabelMeFacade: ordinary street photos, 845 of which no model here ever learned from.

    python eval/labelmefacade.py --data path/to/labelmefacade-master --what app
    python eval/labelmefacade.py --data path/to/labelmefacade-master --what path/to/facade.onnx --split test

The training photos (CMP) are straightened pictures of whole buildings. These are not: trees and cars
stand in front, the camera looks along the street. So this shows what happens outside the training data.

The dataset comes as 100 photos to train on and 845 to test on. Of the 845, 100 picked at random are
"dev", for comparing versions, and the other 745 are "test", for the final number only. The 100
training photos ("train") have been part of our own model's training since its third version.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

SURROUNDINGS, WALL, WINDOW, DOOR, OTHER_PART = range(5)
# their colours -> what it means for us. Black is "various": unlabelled, so it can't be judged.
TRUTH = {(128, 0, 0): "building", (0, 0, 128): "window", (128, 128, 0): "door", (0, 128, 128): "sky",
         (0, 128, 0): "vegetation", (128, 0, 128): "car", (128, 128, 128): "pavement", (128, 64, 0): "road"}
NAMES = list(TRUTH.values())
HOUSE = ("building", "window", "door")


def read_truth(file):
    a = np.array(Image.open(file).convert("RGB")).astype(np.int32)
    code, out = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2], np.full(a.shape[:2], 255, np.uint8)
    for i, c in enumerate(TRUTH):
        out[code == c[0] * 65536 + c[1] * 256 + c[2]] = i
    return out


def app_marker(what):
    """What "Find the parts for me" does in the app. app: all three models; before: without our own,
    as the app was before it existed; edges: our own and SAM 2; demo: our own alone, as on the hosted demo."""
    from core import detect, facade, smart
    clip = detect.load() if what in ("app", "before") else None
    sam = smart.load() if what != "demo" else None
    ours = facade.load() if what != "before" else None
    kind = {"Main wall": WALL, "Window": WINDOW, "Door": DOOR}

    def mark(img):
        out = np.zeros(img.shape[:2], np.uint8)
        found = detect.find(clip, sam, smart.read(sam, img), img, ours) if sam else facade.find(ours, img)
        for part, m in sorted(found, key=lambda f: f[0] != "Main wall"):          # walls first, the rest on top
            out[m] = kind.get(part, OTHER_PART)
        return out
    return mark


def net_marker(file):
    """Our own model, as PyTorch weights (.pt) or exported (.onnx)."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "train"))
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    if file.endswith(".onnx"):
        import onnxruntime
        session = onnxruntime.InferenceSession(file, providers=["CPUExecutionProvider"])
        run = lambda x: session.run(None, {"photo": x})[0][0]
    else:
        import torch
        from model import FacadeNet
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = FacadeNet(pretrained=False).eval().to(device)
        net.load_state_dict(torch.load(file, map_location=device, weights_only=True))

        def run(x):
            with torch.inference_mode():
                return net(torch.from_numpy(x).to(device))[0].cpu().numpy()

    def mark(img, size=512):
        h, w = img.shape[:2]
        s = size / max(h, w)
        nh, nw = round(h * s), round(w * s)
        x = np.zeros((size, size, 3), np.uint8)
        x[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        scores = run((((x.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)[None]))
        best = cv2.resize(scores[:, :nh, :nw].transpose(1, 2, 0), (w, h)).argmax(2)
        return np.array([SURROUNDINGS, WALL, WINDOW, DOOR, OTHER_PART, OTHER_PART], np.uint8)[best]
    return mark


def report(table):
    """table[truth, guess] in pixels -> the numbers in docs/EVALUATION.md"""
    at = {n: i for i, n in enumerate(NAMES)}
    row = lambda *names: table[[at[n] for n in names]].sum(0)
    iou = lambda truth, guess: table[truth, guess].sum() / (table[truth].sum() + table[:, guess].sum() - table[truth, guess].sum())
    house = [at[n] for n in HOUSE]
    both = table[house][:, 1:].sum()
    return {
        "house_iou": both / (table[house].sum() + table[:, 1:].sum() - both),
        "house_found": both / table[house].sum(),
        "window_iou": iou(at["window"], WINDOW),
        "window_found": row("window")[WINDOW] / row("window").sum(),
        "door_iou": iou(at["door"], DOOR),
        "door_found": row("door")[DOOR] / row("door").sum(),
        "door_called_window": row("door")[WINDOW] / row("door").sum(),
        "plants_taken_for_house": row("vegetation")[1:].sum() / row("vegetation").sum(),
        "sky_taken_for_house": row("sky")[1:].sum() / row("sky").sum(),
        "cars_taken_for_house": row("car")[1:].sum() / row("car").sum(),
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--what", default="app", help='app, before, edges, demo (see app_marker), or a .pt or .onnx file')
    a.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    a.add_argument("--limit", type=int, help="a random sample of this many photos, always the same ones")
    a.add_argument("--save", help="write the result to this JSON file")
    a = a.parse_args()
    root = Path(a.data)
    names = [Path(line.strip()).stem for line in open(root / ("train.txt" if a.split == "train" else "test.txt")) if line.strip()]
    if a.split != "train":
        dev = set(np.random.default_rng(1).choice(sorted(names), 100, replace=False))
        names = sorted(n for n in names if (n in dev) == (a.split == "dev"))
    if a.limit:
        names = sorted(np.random.default_rng(0).choice(names, a.limit, replace=False))
    mark = net_marker(a.what) if a.what.endswith((".pt", ".onnx")) else app_marker(a.what)
    tables, start = [], time.time()
    for i, n in enumerate(names):
        img = np.array(Image.open(root / "images" / f"{n}.jpg").convert("RGB"))
        truth, guess = read_truth(root / "labels" / f"{n}.png"), mark(img)
        known = truth != 255
        tables.append(np.bincount(truth[known].astype(np.int64) * 5 + guess[known], minlength=len(NAMES) * 5).reshape(-1, 5))
        if (i + 1) % 50 == 0:
            print(f"{i + 1} of {len(names)}, {(time.time() - start) / (i + 1):.1f} s per photo", flush=True)
    tables = np.stack(tables)
    result = report(tables.sum(0))
    # drawing the photos again 1000 times shows how much the numbers depend on which photos they are
    rng = np.random.default_rng(0)
    draws = [report(tables[rng.integers(0, len(tables), len(tables))].sum(0)) for _ in range(1000)]
    print(f"{a.what}, {len(names)} {a.split} photos, {(time.time() - start) / len(names):.2f} s per photo")
    out = {"what": Path(a.what).name, "split": a.split, "photos": len(names), "results": {}}
    for k, v in result.items():
        lo, hi = np.nanpercentile([d[k] for d in draws], (2.5, 97.5))
        out["results"][k] = [round(float(x), 4) for x in (v, lo, hi)]
        print(f"  {k:24s} {v:.3f}   ({lo:.2f} to {hi:.2f})")
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
