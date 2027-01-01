"""Our own model (train/), as the app uses it: an ONNX file, no PyTorch."""
import sys
from pathlib import Path

import numpy as np
import pytest

from core import detect, facade, quality
from core.regions import load_example

ROOT = Path(__file__).parent.parent
IMG = quality.read_photo(ROOT / "samples" / "indian-house.jpg")
REGIONS = load_example(ROOT / "samples" / "indian-house.json", IMG.shape)[0]
needs_model = pytest.mark.skipif(facade.status() != "ready", reason="onnxruntime is not installed")


def part(*names):
    return np.any([r["mask"] for r in REGIONS if r["part"] in names], axis=0)


@pytest.fixture(scope="module")
def session():
    return facade.load()


def test_model_is_small_enough_for_the_demo():
    assert facade.MODEL.stat().st_size < 20e6


@needs_model
def test_scores_are_probabilities_for_every_pixel(session):
    p = facade.where(session, IMG)
    assert p.shape == (6, *IMG.shape[:2]) and np.allclose(p.sum(0), 1, atol=1e-3)


@needs_model
def test_house_and_openings_are_found(session):
    found = facade.find(session, IMG)
    names = [n for n, _ in found]
    assert names[0] == "Main wall" and {"Window", "Door", "Gate"} <= set(names)
    lower = part("Window") & (np.arange(len(IMG))[:, None] > 500)
    assert max((m & lower).sum() / (m | lower).sum() for n, m in found if n == "Window") > 0.85
    tree = IMG[200:500, :150]                                          # the tree on the left is not part of the house
    everything = np.any([m for _, m in found], axis=0)[200:500, :150]
    assert everything.mean() < 0.15 and tree.size


@needs_model
def test_no_house_no_parts(session):
    sky = np.linspace((90, 140, 215), (190, 215, 240), 600)[:, None].repeat(900, 1).astype(np.uint8)
    assert facade.find(session, sky) == []


@needs_model
def test_runs_without_pytorch(session):
    import subprocess
    code = ("import sys; sys.path.insert(0, '.'); from core import facade, quality; "
            "facade.find(facade.load(), quality.read_photo('samples/modern-house.jpg')); print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert out.stdout.strip() == "False", out.stderr


def blob(x0, y0, x1, y1, shape=(600, 900)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_wide_opening_at_the_ground_is_a_gate():
    house = blob(100, 100, 800, 560).astype(np.float32)
    assert detect._by_shape("Window", blob(200, 380, 480, 555), house) == "Gate"
    assert detect._by_shape("Window", blob(200, 150, 480, 325), house) == "Window"          # the same, upstairs
    assert detect._by_shape("Door", blob(200, 350, 290, 555), house) == "Door"


def test_openings_run_together_are_taken_apart_where_clipseg_sees_several():
    nothing = np.zeros((600, 900), np.float32)
    two = blob(200, 200, 280, 300) | blob(360, 200, 440, 300)
    clip = {"Window": two * 0.9, "Door": nothing, "Gate": nothing}
    one = blob(190, 190, 450, 310) * 0.9
    window = detect._together(clip, one, nothing)["Window"]
    assert window[250, 240] > 0.5 and window[250, 320] < 0.1                                # the wall between them is free again
    alone = detect._together({**clip, "Window": nothing}, one, nothing)["Window"]
    assert alone[250, 320] > 0.45                                                           # nobody disagrees: ours stands


def test_gate_taken_for_a_window_is_held_back():
    nothing, gate = np.zeros((600, 900), np.float32), blob(200, 300, 500, 500)
    out = detect._together({"Window": nothing, "Door": nothing, "Gate": gate * 0.9}, gate * 0.95, nothing)
    assert out["Window"][400, 300] < 0.05
