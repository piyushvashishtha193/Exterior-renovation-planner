import cv2
import numpy as np
from PIL import Image, ImageOps

MIN_SIDE = 480       # px, shorter side
BLUR_REJECT = 15     # laplacian variance below this = unusable
BLUR_WARN = 60


def read_photo(file):
    """Uploaded file -> RGB array at working size, or None if it isn't a readable image.
    Phones store photos sideways with a "rotate me" tag; exif_transpose turns them upright."""
    try:
        return resize_max(np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB")))
    except Exception:       # Pillow raises many kinds of error on damaged files
        return None


def lens(file):
    """35 mm equivalent focal length the phone wrote into the photo, or None."""
    try:
        if hasattr(file, "seek"):
            file.seek(0)
        mm = Image.open(file).getexif().get_ifd(0x8769).get(0xA405)
        return float(mm) if mm and 10 <= mm <= 300 else None
    except Exception:
        return None


def resize_max(img, max_side=1280):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def check_image(img):
    """Returns (ok, problems, tips). ok=False means we refuse the image."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = gray.mean()

    ok, problems, tips = True, [], []

    if min(h, w) < MIN_SIDE:
        ok = False
        problems.append(f"Resolution too low ({w}x{h}).")
        tips.append(f"Use a photo at least {MIN_SIDE}px on the shorter side.")

    if sharpness < BLUR_REJECT:
        ok = False
        problems.append("Photo is too blurry to use.")
        tips.append("Hold the phone steady, tap to focus on the wall, and retake.")
    elif sharpness < BLUR_WARN:
        problems.append("Photo is slightly blurry - edges may be harder to mark.")

    if brightness < 45:
        problems.append("Photo is very dark.")
        tips.append("Shoot in daylight, avoid early morning or evening.")
    elif brightness > 215:
        problems.append("Photo is overexposed.")
        tips.append("Avoid shooting straight into the sun.")

    if w < h * 0.6:
        tips.append("A landscape photo of the full front usually works better.")

    tips.append("Stand straight in front of the house so the facade is not at a sharp angle.")
    return ok, problems, tips, {"sharpness": round(sharpness, 1), "brightness": round(brightness, 1)}


def score(stats, shape):
    """0-100, used to pick the clearest photo when several are uploaded."""
    sharp = min(stats["sharpness"] / 150, 1)
    light = 1 - min(abs(stats["brightness"] - 128) / 128, 1)
    res = min(min(shape[:2]) / 1080, 1)
    return round(100 * (0.5 * sharp + 0.3 * light + 0.2 * res))
