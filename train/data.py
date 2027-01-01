"""The CMP Facade photos as training examples.

606 photos of house fronts, each with a label picture that gives every pixel a class. The labels have
12 classes; the app needs 6, so decoration is counted as the wall it sits on.
"""
import glob
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ["background", "wall", "window", "door", "balcony", "pillar"]
IGNORE = 255                     # pixels that neither reward nor punish the model
SOME_PART = 6                    # part of the house, but the label doesn't say which (street photos, see read_street)
# label value in the files -> our class
#         1 background  2 facade  3 window  4 door  5 cornice  6 sill  7 balcony  8 blind  9 deco  10 molding  11 pillar  12 shop
MERGE = [IGNORE, 0,     1,        2,        3,      1,         1,      4,         2,       1,      1,          5,         IGNORE]
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def split(folder, seed=0):
    """(train, val, test) lists of photos. Always the same for the same seed.

    val is looked at during training to pick the best moment; test is used once, at the very end, so
    its score says how the model does on photos that influenced nothing."""
    # Only CMP's own files: "*.jpg" would also take the street photos in the same folder, test ones included.
    photos = sorted(glob.glob(os.path.join(folder, "**", "cmp_*.jpg"), recursive=True))
    random.Random(seed).shuffle(photos)
    n = len(photos) // 10
    return photos[2 * n:], photos[:n], photos[n:2 * n]


def read(photo):
    img = cv2.cvtColor(cv2.imdecode(np.fromfile(photo, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    from PIL import Image                                          # the labels are palette PNGs: PIL keeps the class numbers
    label = np.array(MERGE, np.uint8)[np.array(Image.open(photo[:-3] + "png"))]
    hidden = photo[:-4] + ".hidden.npy"                            # plants and cars, see occluders.py
    if os.path.exists(hidden):
        score = cv2.resize(np.load(hidden), img.shape[1::-1]).astype(np.float32) / 255
        soft = cv2.GaussianBlur(img, (0, 0), 6).astype(np.float32)
        leafy = soft[..., 1] >= soft[..., [0, 2]].max(2)
        label[score > 0.3] = IGNORE                                # cars, and bare branches the house shows through: don't judge
        label[(score > 0.5) & leafy] = 0                           # leaves are not part of the house
    return img, label


def other_surroundings(img, label, outside, rng):
    """A made-up sky and ground behind the house. In this dataset everything outside the building is
    often plain black or grey, left over from straightening the photos, so a model has hardly seen a
    blue or evening sky and may take one for a wall. outside: beyond the edge of the photo."""
    h, w = label.shape
    skies = [((90, 140, 215), (190, 215, 240)), ((150, 170, 195), (225, 228, 232)), ((20, 40, 95), (235, 160, 90)),
             ((60, 70, 90), (150, 150, 160)), ((235, 238, 242), (250, 250, 250)), ((10, 15, 35), (60, 65, 90)),
             ((15, 50, 120), (240, 185, 70)), ((70, 60, 110), (235, 130, 110))]                     # last two: sunset
    top, bottom = (np.array(c, np.float32) for c in skies[rng.integers(len(skies))])
    ground = np.array([(95, 125, 60), (55, 75, 40), (130, 125, 120), (165, 145, 120), (70, 72, 75)][rng.integers(5)], np.float32)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None] ** rng.uniform(0.6, 1.6)
    made = np.repeat(top * (1 - t) + bottom * t, w, axis=1)
    made[int(h * rng.uniform(0.75, 0.97)):] = ground
    cloud = cv2.resize(rng.normal(0, 1, (6, 8)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    made += cloud[..., None] * rng.uniform(0, 14) + rng.normal(0, 6, (h, w, 1)).astype(np.float32)
    # real surroundings (trees, neighbours) have detail and stay; only flat areas are replaced
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    flat = cv2.blur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (21, 21)) < 6
    where = cv2.GaussianBlur((((label == 0) & flat) | outside).astype(np.float32), (0, 0), 1.5)[..., None]
    label = np.where(outside, 0, label).astype(np.uint8)
    return (img * (1 - where) + made * where).clip(0, 255).astype(np.uint8), label


def street_photos(folder):
    """(train, val) from the 100 photos LabelMeFacade sets aside for training. Its 845 test photos are
    never read here; eval/labelmefacade.py uses them."""
    root = glob.glob(os.path.join(folder, "**", "labelmefacade-master"), recursive=True)
    if not root:
        return [], []
    photos = [os.path.join(root[0], "images", os.path.basename(line.strip())) for line in open(os.path.join(root[0], "train.txt")) if line.strip()]
    random.Random(0).shuffle(photos)
    return photos[20:], photos[:20]


def read_street(photo):
    """An ordinary street photo. Only some windows were labelled by the volunteers who drew these; the
    rest are just "building". So building means "some part of the house" and the model may still say
    window there without being told it is wrong. What is not a house is labelled reliably, and that is
    what the CMP photos can't teach: grass, road, cars, trees and sky."""
    from PIL import Image
    img = cv2.cvtColor(cv2.imdecode(np.fromfile(photo, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    file = os.path.join(os.path.dirname(os.path.dirname(photo)), "labels", os.path.splitext(os.path.basename(photo))[0] + ".png")
    a = np.array(Image.open(file).convert("RGB")).astype(np.int32)
    code, label = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2], np.zeros(a.shape[:2], np.uint8)
    for colour, c in (((128, 0, 0), SOME_PART), ((0, 0, 128), 2), ((128, 128, 0), 3), ((0, 0, 0), IGNORE)):
        label[code == colour[0] * 65536 + colour[1] * 256 + colour[2]] = c
    return img, label


def to_tensor(img):
    return torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))


def fit(img, label, size):
    """Shrink the whole photo into a size x size square, padded; nothing is stretched."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = round(w * s), round(h * s)
    out, lab = np.zeros((size, size, 3), np.uint8), np.full((size, size), IGNORE, np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    lab[:nh, :nw] = cv2.resize(label, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return out, lab


def augment(img, label, size, rng):
    """A different version of the photo every time it is shown.

    500 photos are few for millions of weights: without this the model learns the photos by heart.
    The dataset's photos are all taken straight on, in daylight, of tall buildings. People photograph
    small houses at an angle and at dusk, so the changes go in that direction."""
    h, w = img.shape[:2]
    # a random part of the photo, from a close-up of one floor to the whole building with some space around it
    side = max(h, w) * np.exp(rng.uniform(np.log(0.35), np.log(1.5)))
    shape = np.exp(rng.uniform(-0.3, 0.3))
    cw, ch = side * shape, side / shape
    cx = rng.uniform(min(cw, w) / 2, w - min(cw, w) / 2) if w > cw else w / 2
    cy = rng.uniform(min(ch, h) / 2, h - min(ch, h) / 2) if h > ch else h / 2
    corners = np.float32([[cx - cw / 2, cy - ch / 2], [cx + cw / 2, cy - ch / 2], [cx + cw / 2, cy + ch / 2], [cx - cw / 2, cy + ch / 2]])
    if rng.random() < 0.6:                                         # seen at an angle
        corners += np.float32(rng.uniform(-0.13, 0.13, (4, 2)) * (cw, ch))
    if rng.random() < 0.5:                                         # mirrored
        corners = corners[[1, 0, 3, 2]]
    m = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [size, 0], [size, size], [0, size]]))
    img = cv2.warpPerspective(img, m, (size, size), flags=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)
    label = cv2.warpPerspective(label, m, (size, size), flags=cv2.INTER_NEAREST, borderValue=IGNORE)

    if rng.random() < 0.5:
        outside = cv2.warpPerspective(np.ones((h, w), np.uint8), m, (size, size), flags=cv2.INTER_NEAREST) == 0
        img, label = other_surroundings(img, label, outside, rng)
    x = img.astype(np.float32)
    if rng.random() < 0.15:                                        # other paint: a window is a window in any colour
        x = x[..., rng.permutation(3)]
    if rng.random() < 0.8:                                         # light, contrast and colour cast
        x = (x - 128) * rng.uniform(0.6, 1.4) + 128 * rng.uniform(0.5, 1.35)
        x *= rng.uniform(0.85, 1.15, 3).astype(np.float32)
    if rng.random() < 0.3:                                         # shade falling across the front
        a = np.linspace(rng.uniform(0.4, 1), rng.uniform(0.4, 1), size, dtype=np.float32)
        x *= (a[None, :, None] if rng.random() < 0.5 else a[:, None, None])
    if rng.random() < 0.15:                                        # no colour at all: shape has to be enough
        x[:] = x.mean(2, keepdims=True)
    if rng.random() < 0.25:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.6))
    if rng.random() < 0.25:
        x += rng.normal(0, rng.uniform(2, 10), x.shape).astype(np.float32)
    return x.clip(0, 255).astype(np.uint8), label


class Facades(Dataset):
    def __init__(self, photos, size, training):
        self.photos, self.size, self.training = photos, size, training

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, i):
        photo = self.photos[i]
        img, label = read_street(photo) if "labelmefacade" in photo else read(photo)
        if self.training:
            img, label = augment(img, label, self.size, np.random.default_rng(torch.randint(2 ** 31, (1,)).item()))
        else:
            img, label = fit(img, label, self.size)
        return to_tensor(img), torch.from_numpy(label.astype(np.int64))
