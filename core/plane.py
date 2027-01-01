"""Measures on the real wall instead of on the photo.

A wall photographed at an angle shrinks with distance: far windows look smaller, and a pixel there
covers more wall. From the four corners of anything that is really a rectangle (the front of the
house, a large window) a homography maps photo pixels to the flat wall. Every pixel then has its own
position in feet and its own area, so nothing has to be redrawn or cropped to measure it.

Without corners the wall is taken as facing the camera: one scale for the whole photo, as before.
"""
import numpy as np

PHONE_LENS = 26.0       # mm, 35 mm equivalent: the main camera of nearly every phone
FILM = 43.27            # mm, diagonal of 35 mm film
NEAR = 0.15             # a point this many times closer to the horizon than the marked corners is unusable
MIN_SHARE = 0.01        # smaller rectangles than 1% of the photo magnify every click error


def order_corners(pts):
    """Four points in any order -> top left, top right, bottom right, bottom left. None if they
    don't form a sensible four-sided shape."""
    p = np.array(pts, np.float64)
    c = p.mean(0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]         # clockwise on screen
    p = np.roll(p, -int(np.argmin(p.sum(1))), axis=0)                     # start at the top left
    e = np.roll(p, -1, axis=0) - p
    turn = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    return p if (turn > 1e-6).all() else None


def quad_area(p):
    x, y = np.array(p, np.float64).T
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def _proportions(p, shape, lens):
    """Width / height of the real rectangle behind four corners (Zhang and He, "Whiteboard scanning
    and image enhancement"). The lens is needed for this: the same four corners can be a wide wall
    seen at an angle or a narrow one seen straight on."""
    h, w = shape[:2]
    f = (lens or PHONE_LENS) / FILM * np.hypot(w, h)
    k = np.linalg.inv(np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]))
    tl, tr, br, bl = (np.array([x, y, 1.0]) for x, y in p)
    k2 = np.cross(tl, br) @ bl / (np.cross(tr, br) @ bl)
    k3 = np.cross(tl, br) @ tr / (np.cross(bl, br) @ tr)
    across, down = k @ (k2 * tr - tl), k @ (k3 * bl - tl)                 # the wall's two directions
    return np.linalg.norm(across) / np.linalg.norm(down)


def homography(src, dst):
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    return np.linalg.svd(np.array(a, np.float64))[2][-1].reshape(3, 3)


class Plane:
    """Where each photo pixel lies on the wall. ft_per_unit scales it; unit = one photo pixel in the
    middle of the marked corners, so "pixels per foot" keeps its meaning."""

    def __init__(self, shape, corners=None, lens=None):
        self.shape, self.matrix, self.ft_per_unit, self._maps = tuple(shape[:2]), None, 1.0, None
        corners = order_corners(corners) if corners is not None and len(corners) == 4 else None
        if corners is None or quad_area(corners) < MIN_SHARE * self.shape[0] * self.shape[1]:
            return
        wide = _proportions(corners, shape, lens)
        if not 0.05 < wide < 50:
            return
        m = homography(corners, [(0, 0), (wide, 0), (wide, 1), (0, 1)])
        c = corners.mean(0)
        m /= m[2] @ [*c, 1]                                               # depth 1 at the marked corners
        m = np.diag([1 / np.sqrt(abs(np.linalg.det(m))), 1 / np.sqrt(abs(np.linalg.det(m))), 1]) @ m
        self.matrix = m

    @property
    def angled(self):
        return self.matrix is not None

    def scaled(self, ft_per_unit):
        self.ft_per_unit = ft_per_unit
        return self

    def points(self, pts):
        """Photo points -> feet on the wall."""
        p = np.array(pts, np.float64).reshape(-1, 2)
        if self.matrix is not None:
            q = np.c_[p, np.ones(len(p))] @ self.matrix.T
            p = q[:, :2] / np.maximum(q[:, 2:], NEAR)
        return p * self.ft_per_unit

    def photo_points(self, pts):
        """Feet on the wall -> photo points."""
        p = np.array(pts, np.float64).reshape(-1, 2) / self.ft_per_unit
        if self.matrix is None:
            return p
        q = np.c_[p, np.ones(len(p))] @ np.linalg.inv(self.matrix).T
        return q[:, :2] / q[:, 2:]

    def maps(self):
        """(x, y, sqft) of every pixel: position of its middle in feet, and the wall area it covers."""
        if self._maps is None:
            h, w = self.shape
            y, x = np.mgrid[0:h, 0:w].astype(np.float64)
            if self.matrix is None:
                self._maps = x, y, np.ones((h, w))
            else:
                m = self.matrix
                d = np.maximum(m[2, 0] * x + m[2, 1] * y + m[2, 2], NEAR)
                self._maps = ((m[0, 0] * x + m[0, 1] * y + m[0, 2]) / d, (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / d,
                              abs(np.linalg.det(m)) / d ** 3)
        x, y, a = self._maps
        return x * self.ft_per_unit, y * self.ft_per_unit, a * self.ft_per_unit ** 2

    def too_far(self, mask):
        """True if part of the mask runs towards the horizon, where sizes can't be trusted."""
        if self.matrix is None or not mask.any():
            return False
        ys, xs = np.nonzero(mask)
        return bool((self.matrix[2] @ np.stack([xs, ys, np.ones(len(xs))]) < 2 * NEAR).any())


def as_plane(scale, shape):
    """Accepts a Plane, or a plain ft-per-pixel number for a wall facing the camera. Checked by what
    it can do, not by class: when the app is updated while someone is using it, their session still
    holds a Plane of the previous version."""
    return scale if hasattr(scale, "maps") else Plane(shape).scaled(scale)
