"""A fixed camera above a flat floor: picture (pixels) <-> floor (metres).

Floor axes: x to the right, y away from the camera, z up. Unless marks with known
places are given, the point straight below the camera is x = 0, y = 0.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np


def rotation(tilt, roll):
    """Floor axes -> camera axes (x right, y down, z forward)."""
    st, ct, sr, cr = np.sin(tilt), np.cos(tilt), np.sin(roll), np.cos(roll)
    down = np.array([[1, 0, 0], [0, -st, -ct], [0, ct, -st]])
    return np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ down


def bend(u, k1):
    """Lens distortion, the k1 term of OpenCV. Past the point where the model folds back it is held."""
    r2 = (u ** 2).sum(-1, keepdims=True)
    if k1 < 0:
        r2 = np.minimum(r2, -1 / (3 * k1))
    return u * (1 + k1 * r2)


def unbend(d, k1):
    """The inverse of bend(). NaN where no straight ray gives this pixel."""
    if k1 == 0:
        return d.copy()
    rd = np.sqrt((d ** 2).sum(-1, keepdims=True))
    r = rd.copy()
    if k1 < 0:
        r = np.minimum(r, .98 * np.sqrt(-1 / (3 * k1)))
    for _ in range(30):
        r = r - (r * (1 + k1 * r ** 2) - rd) / np.maximum(1 + 3 * k1 * r ** 2, 1e-6)
    ok = np.abs(r * (1 + k1 * r ** 2) - rd) < 1e-6
    return np.where(ok, d * np.where(rd > 0, r / np.where(rd > 0, rd, 1), 1), np.nan)


@dataclass
class Camera:
    width: int
    height_px: int
    focal: float                 # pixels
    tilt: float                  # radians below the horizon
    roll: float                  # radians
    height: float                # metres above the floor
    k1: float = 0.0
    x: float = 0.0               # where the camera stands on the floor, metres
    y: float = 0.0
    heading: float = 0.0         # radians, turned to the left from the y axis
    cov: list | None = field(default=None, repr=False)   # of focal(log), tilt, roll, height(log), k1, x, y, heading

    def _turn(self):
        c, s = np.cos(self.heading), np.sin(self.heading)
        return np.array([[c, -s], [s, c]])

    def to_picture(self, floor, z=0.0):
        """Metres on the floor (N x 2), and height above it -> pixels (N x 2). NaN behind the camera."""
        p = np.atleast_2d(np.asarray(floor, float))
        q = (p[:, :2] - [self.x, self.y]) @ self._turn()
        c = np.c_[q, np.broadcast_to(z, len(q)) - self.height] @ rotation(self.tilt, self.roll).T
        front = c[:, 2:] > 1e-6
        u = c[:, :2] / np.where(front, c[:, 2:], np.nan)
        return bend(u, self.k1) * self.focal + [self.width / 2, self.height_px / 2]

    def to_floor(self, pixels, z=0.0):
        """Pixels (N x 2) -> metres on the floor (N x 2). NaN for pixels above the horizon."""
        p = np.atleast_2d(np.asarray(pixels, float))
        u = unbend((p - [self.width / 2, self.height_px / 2]) / self.focal, self.k1)
        d = np.c_[u, np.ones(len(u))] @ rotation(self.tilt, self.roll)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(d[:, 2] < -1e-9, (np.asarray(z) - self.height) / d[:, 2], np.nan)
        s = np.where(s > 0, s, np.nan)
        return (d[:, :2] * s[:, None]) @ self._turn().T + [self.x, self.y]

    def _vector(self):
        return np.array([np.log(self.focal), self.tilt, self.roll, np.log(self.height), self.k1, self.x, self.y, self.heading])

    def _moved(self, v):
        return Camera(self.width, self.height_px, float(np.exp(v[0])), *map(float, v[1:3]), float(np.exp(v[3])), *map(float, v[4:8]))

    def distance(self, a, b, click=1.0):
        """Metres between two pixels on the floor, and its likely error (one standard deviation).

        The error holds both the camera and the two pixels themselves, each about `click` pixels off.
        """
        def f(c):
            q = c.to_floor([a, b])
            return np.array([np.hypot(*(q[1] - q[0]))])
        d = float(f(self)[0])
        hand = 0.0
        for k in range(4):
            p = np.array([a, b], float)
            p[k // 2, k % 2] += .5
            hand += (2 * click * (float(np.hypot(*np.diff(self.to_floor(p), axis=0)[0])) - d)) ** 2
        return d, float(np.hypot(self._spread(f)[0], np.sqrt(hand)))

    def error_at(self, pixels):
        """Likely error in the scale at each pixel, as a part of 1 (0.02 = 2%). One standard deviation.

        It covers how well the marks fix the camera. It does not cover a floor that is not flat.
        """
        p = np.atleast_2d(np.asarray(pixels, float))
        def f(c):
            a, b, e = c.to_floor(p), c.to_floor(p + [4, 0]), c.to_floor(p + [0, 4])
            u, v = b - a, e - a
            return .5 * np.log(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]))
        return self._spread(f)

    def _spread(self, f):
        if self.cov is None:
            raise ValueError("this camera carries no error estimate: it was not made by solve()")
        v, J = self._vector(), []
        for i in range(8):
            h = 1e-5
            up, down = v.copy(), v.copy()
            up[i] += h
            down[i] -= h
            J.append((f(self._moved(up)) - f(self._moved(down))) / (2 * h))
        J = np.array(J)
        return np.sqrt(np.maximum(np.einsum("in,ij,jn->n", J, np.asarray(self.cov), J), 0))

    def opencv(self):
        """K, distortion, R, t for cv2.projectPoints. World = floor metres with z up."""
        K = np.array([[self.focal, 0, self.width / 2], [0, self.focal, self.height_px / 2], [0, 0, 1.]])
        T = np.eye(3)
        T[:2, :2] = self._turn().T
        R = rotation(self.tilt, self.roll) @ T
        return K, np.array([self.k1, 0, 0, 0, 0.]), R, -R @ np.array([self.x, self.y, self.height])

    def save(self, path):
        with open(path, "w", encoding="utf8") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf8") as f:
            return cls(**json.load(f))
