"""Trains FacadeNet on the CMP Facade photos.

    python train/train.py --data path/to/facades --out path/for/results

One epoch shows the model every training photo once (each time changed a little, see data.augment).
After an epoch it is tested on the validation photos, and the best version so far is kept.
Stop it any time; run the same command with --resume to carry on.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from data import CLASSES, IGNORE, SOME_PART, Facades, split, street_photos
from model import FacadeNet


def class_weights(photos):
    """Rare classes count for more. Doors are 1% of all pixels: without this, a model that never says
    "door" would still be 99% right. The square root keeps it from overdoing it."""
    from data import read
    n = np.zeros(len(CLASSES))
    for p in photos[::5]:
        label = read(p)[1]
        n += np.bincount(label[label != IGNORE], minlength=len(CLASSES))
    w = 1 / np.sqrt(n / n.sum())
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def loss_fn(out, label, weights):
    """Cross entropy judges every pixel alone. Dice judges each class as a shape: how much of it was
    covered, and how much was claimed wrongly. Together they give clean regions, also for small parts."""
    exact = torch.where(label == SOME_PART, IGNORE, label)
    ce = F.cross_entropy(out, exact, weight=weights, ignore_index=IGNORE, label_smoothing=0.05, reduction="sum")
    some = label == SOME_PART
    total = weights[exact[exact != IGNORE]].sum() + weights[1] * some.sum()
    if some.any():                                                 # right as long as it isn't called background
        house = torch.logsumexp(out[:, 1:], 1) - torch.logsumexp(out, 1)
        ce = ce - weights[1] * house[some].sum()
    ce = ce / total.clamp(min=1)
    label = exact
    known = (label != IGNORE).unsqueeze(1)
    p = out.softmax(1) * known
    t = F.one_hot(label.clamp(max=len(CLASSES) - 1), len(CLASSES)).permute(0, 3, 1, 2) * known
    both, size = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
    present = t.sum((0, 2, 3)) > 0                                 # a class that isn't in these photos can't be scored
    dice = (1 - (2 * both + 1) / (size + 1))[present]
    return ce + (dice.mean() if len(dice) else 0)                  # a batch may hold nothing that can be judged as a shape


@torch.inference_mode()
def score(net, loader, device):
    """IoU per class: pixels where prediction and label agree, divided by pixels where either says so.
    1 is perfect. All photos are counted together, so a photo without a door doesn't distort doors."""
    net.eval()
    k = len(CLASSES)
    table = torch.zeros(k, k, device=device)                       # rows: true class, columns: predicted class
    for x, label in loader:
        guess = net(x.to(device)).argmax(1)
        label = label.to(device)
        ok = label < k
        table += torch.bincount(label[ok] * k + guess[ok], minlength=k * k).reshape(k, k)
    right = table.diag()
    return (right / (table.sum(0) + table.sum(1) - right)).cpu().numpy(), table.cpu().numpy()


@torch.inference_mode()
def street_score(net, loader, device):
    """IoU of "house" against everything else on street photos."""
    net.eval()
    both = either = 0
    for x, label in loader:
        guess, label = net(x.to(device)).argmax(1) > 0, label.to(device)
        ok, house = label != IGNORE, label > 0
        both += (guess & house & ok).sum().item()
        either += ((guess | house) & ok).sum().item()
    return both / max(either, 1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--size", type=int, default=512)
    a.add_argument("--epochs", type=int, default=80)
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--resume", action="store_true")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True

    train, val, _ = split(a.data)
    street, street_val = street_photos(a.data)
    never = {Path(p).stem for p in split(a.data)[2]}                # no test photo may ever be learned from
    for file in Path(a.data).rglob("labelmefacade-master/test.txt"):
        never |= {Path(line.strip()).stem for line in open(file) if line.strip()}
    assert never.isdisjoint(Path(p).stem for p in train + val + street + street_val), "a test photo is in the training data"
    print(f"{len(train)} facades and {len(street)} street photos to learn from, {len(val)} and {len(street_val)} to check on, running on {device}", flush=True)
    loader = DataLoader(Facades(train + street * 2, a.size, True), a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                        pin_memory=True, persistent_workers=a.workers > 0)
    check = DataLoader(Facades(val, a.size, False), a.batch)
    check_street = DataLoader(Facades(street_val, a.size, False), a.batch)

    net = FacadeNet().to(device)
    weights = class_weights(train).to(device)
    print("class weights", dict(zip(CLASSES, weights.cpu().numpy().round(2).tolist())), flush=True)
    # The encoder already knows a lot from ImageNet, so it is changed gently; the new decoder learns 5 times faster.
    groups = [{"params": net.encoder.parameters(), "lr": a.lr / 5},
              {"params": [p for n, p in net.named_parameters() if not n.startswith("encoder")], "lr": a.lr}]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.05)
    steps = a.epochs * len(loader)
    warm = 2 * len(loader)                                         # start carefully, then slow down along a cosine
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / warm, 1) * (
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1)))))

    # A running average of the weights over the last few hundred steps. Single steps jump around with
    # the photos they happened to see; the average is steadier and does better on new photos.
    average = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.995), use_buffers=True)

    start, best = 0, 0.0
    if a.resume and (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location=device, weights_only=True)
        net.load_state_dict(saved["net"])
        average.load_state_dict(saved["average"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        start, best = saved["epoch"] + 1, saved["best"]
        print("carrying on from epoch", start, flush=True)
    else:
        (out / "log.csv").write_text("epoch,loss," + ",".join(CLASSES) + ",mean\n")

    for epoch in range(start, a.epochs):
        net.train()
        t, total = time.time(), 0.0
        for x, label in loader:
            loss = loss_fn(net(x.to(device, non_blocking=True)), label.to(device, non_blocking=True), weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)   # one odd photo can't throw the model off
            optimizer.step()
            schedule.step()
            average.update_parameters(net)
            total += loss.item()
        iou, _ = score(average, check, device)
        mean = float(iou.mean())
        outside = street_score(average, check_street, device) if street_val else float("nan")
        if street_val:                                             # good on both kinds of photo, not just on one
            mean = (mean + outside) / 2
        if mean > best:
            best = mean
            torch.save(average.module.state_dict(), out / "best.pt")
        torch.save({"net": net.state_dict(), "average": average.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "epoch": epoch, "best": best}, out / "last.pt")
        with open(out / "log.csv", "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(total / len(loader), 4), *iou.round(4), round(mean, 4)])
        print(f"epoch {epoch:3d}  loss {total / len(loader):.3f}  IoU " + "  ".join(
            f"{c} {v:.2f}" for c, v in zip(CLASSES, iou)) + f"  street {outside:.2f}  score {mean:.3f}{' *' if mean == best else ''}  {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
