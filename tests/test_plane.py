"""A wall photographed at an angle, with a made-up camera so the true sizes are known exactly."""
import cv2
import numpy as np
import pytest

from core import estimate, project, render
from core.plane import FILM, PHONE_LENS, Plane, order_corners
from core.regions import exclusive_masks, new_region

SHAPE = (960, 1280)
CAT = estimate.load_catalog("data/materials.csv")
WALL, DOOR, FAR_WINDOW, RAILING = (0, 0, 30, 12), (2, 5, 5.2, 12), (24, 3, 29, 7), (8, 1, 22, 3)      # ft: left, top, right, bottom


def camera(turn, tilt=0.0, lens=PHONE_LENS, away=32.0):
    """ft on the wall -> photo pixels, for a phone turned sideways (degrees) and tilted up."""
    f = lens / FILM * np.hypot(*SHAPE)
    a, b = np.radians(turn), np.radians(tilt)
    turned = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    tilted = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])

    def see(pts):
        p = np.c_[np.array(pts, float) - (15, 6), np.zeros(len(pts))] @ (tilted @ turned).T + (0, 0, away)
        return p[:, :2] / p[:, 2:] * f + (SHAPE[1] / 2, SHAPE[0] / 2)
    return see


def quad(r):
    return [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]


def mask(see, r):
    fine = cv2.fillConvexPoly(np.zeros((SHAPE[0] * 4, SHAPE[1] * 4), np.uint8), np.round(see(quad(r)) * 4 + 1.5).astype(np.int32), 1)
    return cv2.resize(fine * 255, SHAPE[::-1], interpolation=cv2.INTER_AREA) > 127


def wall_plane(see, lens=None):
    """What the app does: four corners of the wall, then a 7 ft door for the scale."""
    plane = Plane(SHAPE, see(quad(WALL)), lens)
    top, bottom = see([(3.6, 5), (3.6, 12)])
    return plane.scaled(estimate.scale_from_reference(top, bottom, 7.0, plane))


@pytest.mark.parametrize("turn, tilt", [(20, 0), (35, 0), (-35, 0), (40, 8), (25, -6)])
def test_sizes_are_right_at_an_angle(turn, tilt):
    see = camera(turn, tilt)
    plane = wall_plane(see)
    assert plane.angled
    for r in (WALL, DOOR, FAR_WINDOW):
        area, _ = estimate.measure(mask(see, r), plane)
        assert area == pytest.approx((r[2] - r[0]) * (r[3] - r[1]), rel=0.03)
    assert estimate.measure(mask(see, RAILING), plane)[1] == pytest.approx(14, rel=0.03)
    assert estimate.piece_heights(mask(see, FAR_WINDOW), plane)[0] == pytest.approx(4, rel=0.03)


def test_one_scale_for_the_whole_photo_gets_it_wrong():
    see = camera(35)
    top, bottom = see([(3.6, 5), (3.6, 12)])
    flat = estimate.scale_from_reference(top, bottom, 7.0)
    wrong = estimate.measure(mask(see, FAR_WINDOW), flat)[0]
    assert abs(wrong - 20) / 20 > 0.3                     # the reason plane.py exists


def test_lens_written_in_the_photo_is_used():
    see = camera(35, lens=50.0, away=62.0)           # further back, so all of the wall fits
    right, guessed = (estimate.measure(mask(see, WALL), wall_plane(see, lens))[0] for lens in (50.0, None))
    assert right == pytest.approx(360, rel=0.02) and abs(guessed - 360) > abs(right - 360)


def test_facing_the_wall_changes_nothing():
    see = camera(0)
    flat = estimate.scale_from_reference(*see([(3.6, 5), (3.6, 12)]), 7.0)
    for r in (WALL, FAR_WINDOW):
        m = mask(see, r)
        assert estimate.measure(m, wall_plane(see))[0] == pytest.approx(estimate.measure(m, flat)[0], rel=0.01)


def test_corners_in_any_order_and_bad_corners():
    good = [(100, 100), (900, 150), (880, 700), (120, 800)]
    for order in ([0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]):
        assert np.allclose(order_corners([good[i] for i in order]), good)
    assert not Plane(SHAPE, [(100, 100), (200, 100), (300, 100), (400, 100)]).angled        # on one line
    assert not Plane(SHAPE, [(100, 100), (900, 100), (900, 700), (880, 120)]).angled        # bent inwards
    assert not Plane(SHAPE, [(100, 100), (110, 100), (110, 110), (100, 110)]).angled        # far too small
    assert not Plane(SHAPE, good[:3]).angled and not Plane(SHAPE).angled


def test_feet_and_photo_points_convert_both_ways():
    plane = wall_plane(camera(30, 5))
    pts = np.array([(200.0, 300.0), (900.0, 500.0)])
    assert np.allclose(plane.photo_points(plane.points(pts)), pts)


def test_tiles_shrink_with_distance():
    see = camera(40)
    plane, wall = wall_plane(see), new_region("Main wall", mask(see, WALL), "manual")
    wall["material"], wall["color"] = "ACP panels (8x4 ft)", "#C0C0C0"         # dark line every 4 ft
    img = np.full((*SHAPE, 3), 170, np.uint8)
    out = render.apply_design(img, [wall], exclusive_masks([wall]), CAT, 1 / plane.ft_per_unit, plane)
    row = out[int(see([(15, 6.9)])[0][1])].mean(1)
    lines = [x for x in range(2, SHAPE[1] - 2) if row[x] < row[max(x - 12, 0):x + 13].mean() - 25 and row[x] == row[x - 2:x + 3].min()]
    gaps = np.diff(lines)
    assert len(gaps) >= 5 and (gaps[0] > 1.3 * gaps[-1] or gaps[-1] > 1.3 * gaps[0])
    assert (out[~cv2.dilate(wall["mask"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)] == 170).all()


def test_project_keeps_the_corners():
    data = project.save(np.zeros((60, 90, 3), np.uint8), [], [], 7.0, CAT, {}, corners=[(1, 2), (50, 3), (50, 40), (2, 41)], lens=24.0)
    p = project.load(data)
    assert p["corners"] == [(1, 2), (50, 3), (50, 40), (2, 41)] and p["lens"] == 24.0


def test_plane_from_before_an_update_still_works():
    import importlib
    from core import plane as module
    old = wall_plane(camera(30))
    m = mask(camera(30), FAR_WINDOW)
    before = estimate.measure(m, old)
    importlib.reload(module)                              # what Streamlit does when the code changes
    importlib.reload(estimate)
    assert type(old) is not module.Plane
    assert estimate.measure(m, old) == before and estimate.piece_heights(m, old)
