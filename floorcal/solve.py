"""Find the camera from marks of known size on the floor.

Marks file (JSON), all places in pixels:
  size      [width, height] of the picture
  rows      [{"name", "spacing": metres, "points": [[u, v], ...]}]        equal steps on a straight line (crossing stripes, tiles, parking bays)
  lengths   [{"name", "metres": m, "points": [[u, v], [u, v]]}]           two points a known distance apart
  places    [{"name", "xy": [x, y], "point": [u, v]}]                     points with a known place on the floor
  uprights  [{"name", "foot": [u, v], "top": [u, v], "metres": m or none}] posts, door frames, walls: things that stand upright
  known     {"height": metres, "focal": pixels}                           what you already know (optional)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .camera import Camera

CLICK = 1.0          # a hand click is about this many pixels off
# Mild expectations, only felt when the marks say little: (middle, spread)
EXPECT = {"focal": (np.log(1.0), .8), "roll": (0, .15), "k1": (0, .15)}      # focal: log of focal / picture width


class MarksError(ValueError):
    """The marks file can't be used. The text says what to change."""


@dataclass
class Result:
    camera: Camera
    miss: float                                   # typical distance between a click and the solved mark, pixels
    worst: list = field(default_factory=list)     # [(name, pixels)], most off first
    checks: list = field(default_factory=list)    # [(name, known metres, measured metres, likely error)], each solved without it and its neighbours
    notes: list = field(default_factory=list)


def read(path):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def _tidy(m):
    if not isinstance(m, dict) or len(m.get("size", ())) != 2:
        raise MarksError('"size" is missing: give [width, height] of the picture')
    out = {"size": [int(v) for v in m["size"]], "known": dict(m.get("known") or {})}
    bad = set(out["known"]) - {"height", "focal"}
    if bad:
        raise MarksError(f'"known" can hold height and focal, not {", ".join(sorted(bad))}')

    def pts(v, n, name):
        try:
            a = np.asarray(v, float).reshape(-1, 2)
        except (TypeError, ValueError):
            raise MarksError(f"{name}: points must be [u, v] pairs") from None
        if not np.isfinite(a).all() or (len(a) != n if n > 0 else len(a) < -n):
            raise MarksError(f"{name}: needs {'' if n > 0 else 'at least '}{abs(n)} point{'s' if abs(n) > 1 else ''}, got {len(a)}")
        return a

    def metres(v, name):
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v) or v <= 0:
            raise MarksError(f"{name}: give its real size in metres, more than 0")
        return float(v)

    def each(kind):
        for i, e in enumerate(m.get(kind) or []):
            yield e, str(e.get("name") or f"{kind} {i + 1}")
    out["rows"] = [(n, metres(e.get("spacing"), n), pts(e.get("points"), -3, n)) for e, n in each("rows")]
    out["lengths"] = [(n, metres(e.get("metres"), n), pts(e.get("points"), 2, n)) for e, n in each("lengths")]
    out["places"] = [(n, pts([e.get("xy")], 1, n)[0], pts([e.get("point")], 1, n)[0]) for e, n in each("places")]
    out["uprights"] = [(n, None if e.get("metres") is None else metres(e["metres"], n), pts([e.get("foot"), e.get("top")], 2, n)) for e, n in each("uprights")]
    for k, v in out["known"].items():
        out["known"][k] = metres(v, k)
    return out


class _Problem:
    """Every row, length and post keeps its own unknown place on the floor. All misses are in pixels."""

    def __init__(self, m):
        self.m, (self.W, self.H) = m, m["size"]
        self.placed = bool(m["places"])
        self.sizes = bool(m["rows"] or m["lengths"] or len(m["places"]) > 1 or "height" in m["known"] or any(u[1] for u in m["uprights"]))
        seen = [e[2].reshape(-1, 2) for k in ("rows", "lengths", "places", "uprights") for e in m[k]]
        self.clicks = np.concatenate(seen) if seen else np.zeros((0, 2))
        self.cuts = np.cumsum([len(e) for e in seen])[:-1]
        # for each mark with its own unknowns: (first unknown, how many, its rows in residuals())
        self.own, c, at = [], 5 + 3 * self.placed, 0
        for kind in ("rows", "lengths", "places", "uprights"):
            for e in m[kind]:
                k = 0 if kind == "places" else 2 + (e[1] is None) if kind == "uprights" else 3
                size = 2 * e[2].reshape(-1, 2).shape[0]
                if k:
                    self.own.append((c, k, slice(at, at + size)))
                c, at = c + k, at + size
        clicks = 2 * sum(len(r[2]) for r in m["rows"]) + 4 * len(m["lengths"]) + 2 * len(m["places"]) + 4 * len(m["uprights"])
        own = 3 * len(m["rows"]) + 3 * len(m["lengths"]) + sum(2 + (u[1] is None) for u in m["uprights"])
        self.facts = clicks - own - 3 * self.placed

    def camera(self, v):
        pose = v[5:8] if self.placed else (0, 0, 0)
        return Camera(self.W, self.H, float(np.exp(v[0]) * self.W), float(v[1]), float(v[2]), float(np.exp(v[3])), float(v[4]), *map(float, pose))

    def lines(self, cam):
        """First guess for where each mark lies, from a guessed camera. None when a mark would be in the sky."""
        o = []
        for _, step, p in self.m["rows"] + self.m["lengths"]:
            q = cam.to_floor(p)
            if not np.isfinite(q).all():
                return None
            n = np.arange(len(q)) - (len(q) - 1) / 2
            d = (n[:, None] * q).sum(0)
            o += [*q.mean(0), np.arctan2(d[1], d[0])]
        for _, tall, p in self.m["uprights"]:
            q = cam.to_floor(p[:1])[0]
            if not np.isfinite(q).all():
                return None
            o += [*q] + ([] if tall else [np.log(cam.height / 3)])
        return o

    def guess(self, f, tilt):
        """Set the height so that the known sizes come out right on average."""
        cam = Camera(self.W, self.H, f * self.W, tilt, 0, 1.0)
        r = []
        for _, step, p in self.m["rows"] + self.m["lengths"]:
            q = cam.to_floor(p)
            r += list(np.log(step / np.maximum(np.hypot(*np.diff(q, axis=0).T), 1e-9)))
        P = self.m["places"]
        pose = []
        if P:
            q, w = cam.to_floor([e[2] for e in P]), np.array([e[1] for e in P])
            if not np.isfinite(q).all():
                return None
            a, b = [(z - z.mean(0)) @ [1, 1j] for z in (q, w)]
            if len(P) > 1:
                t = (b * a.conj()).sum() / max((abs(a) ** 2).sum(), 1e-12)
                r += [np.log(max(abs(t), 1e-9))] * len(P)
                turn = np.angle(t)
            else:
                turn = 0
        if r and not np.isfinite(r).all():
            return None
        h = self.m["known"].get("height") or (np.exp(np.median(r)) if r else 4.0)
        if P:
            c, s = np.cos(turn), np.sin(turn)
            pose = [*(w.mean(0) - np.array([[c, -s], [s, c]]) @ q.mean(0) * h), turn]
        v = [np.log(f), tilt, 0, np.log(h), 0, *pose]
        own = self.lines(self.camera(np.array(v)))
        return None if own is None else np.array(v + own)

    def misses(self, v):
        """Solved minus clicked, in pixels, one array for each mark. All marks go through the camera in one call."""
        i, xy, z = 5 + 3 * self.placed, [], []
        for _, step, p in self.m["rows"] + self.m["lengths"]:
            n = (np.arange(len(p)) - (len(p) - 1) / 2) * step
            x, y, a = v[i:i + 3]
            i += 3
            xy.append(np.c_[x + n * np.cos(a), y + n * np.sin(a)])
            z.append(np.zeros(len(p)))
        for _, w, _ in self.m["places"]:
            xy.append(w[None])
            z.append(np.zeros(1))
        for _, tall, _ in self.m["uprights"]:
            xy.append(np.array([v[i:i + 2]] * 2))
            i += 2
            if tall is None:
                tall = np.exp(min(v[i], 6))
                i += 1
            z.append(np.array([0, tall]))
        d = self.camera(v).to_picture(np.concatenate(xy), np.concatenate(z)) - self.clicks
        return np.split(d, self.cuts)

    def residuals(self, v):
        r = np.concatenate([e.ravel() for e in self.misses(v)]) / CLICK
        r = np.nan_to_num(np.clip(r, -1e4, 1e4), nan=1e4)
        k = self.m["known"]
        extra = [(v[0] - EXPECT["focal"][0]) / EXPECT["focal"][1], v[2] / EXPECT["roll"][1], v[4] / EXPECT["k1"][1]]
        if "focal" in k:
            extra.append((v[0] - np.log(k["focal"] / self.W)) / .002)
        if "height" in k:
            extra.append((v[3] - np.log(k["height"])) / .002)
        return np.r_[r, extra]

    def slopes(self, v):
        """The derivative of residuals(). A mark's own unknowns move only that mark, so one step can test all marks together."""
        base, n, h = self.residuals(v), 5 + 3 * self.placed, 1e-6
        J = np.zeros((len(base), len(v)))
        for i in range(n):
            w = v.copy()
            w[i] += h
            J[:, i] = (self.residuals(w) - base) / h
        for turn in range(3):
            w = v.copy()
            now = [(c + turn, rows) for c, k, rows in self.own if turn < k]
            for c, _ in now:
                w[c] += h
            d = (self.residuals(w) - base) / h if now else base
            for c, rows in now:
                J[rows, c] = d[rows]
        return J

    def solve(self, start=None):
        starts = [start] if start is not None else [self.guess(f, t) for f in self.focals() for t in np.radians([8, 18, 30, 45, 60, 78])]
        starts = [s for s in starts if s is not None]
        if not starts:
            raise MarksError("no camera fits: are some marks above the horizon, or is a point swapped?")
        starts.sort(key=lambda s: np.minimum(self.residuals(s) ** 2, 400).sum())
        lo, hi = np.full(len(starts[0]), -np.inf), np.full(len(starts[0]), np.inf)
        lo[:5], hi[:5] = [np.log(.15), .01, -.8, np.log(.05), -.6], [np.log(30), np.pi / 2 - .001, .8, np.log(5000), .6]
        def run(x, most):
            return least_squares(self.residuals, np.clip(x, lo + 1e-6, hi - 1e-6), jac=self.slopes, bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=3, max_nfev=most)
        first = sorted((run(s, 12) for s in starts[:6]), key=lambda r: r.cost)      # a short try from six cameras, then the best two to the end
        return min((run(r.x, 200) for r in first[:2]), key=lambda r: r.cost)

    def focals(self):
        return [self.m["known"]["focal"] / self.W] if "focal" in self.m["known"] else [.5, .8, 1.3, 2.2, 4]


def _finish(prob, r):
    J = r.jac
    miss = np.concatenate([np.hypot(*e.T) for e in prob.misses(r.x)])
    typical = float(np.sqrt((miss ** 2).mean()))
    free = max(prob.facts - 5, 1)
    noise = max(1.0, np.sqrt(2 * r.cost / free)) if prob.facts > 5 else 1.0
    n = 5 + 3 * prob.placed
    C = np.linalg.pinv(J.T @ J)[:n, :n] * noise ** 2
    cov = np.zeros((8, 8))
    cov[:n, :n] = C
    cam = prob.camera(r.x)
    cam.cov = cov.tolist()
    return cam, typical


def solve(marks, check=True):
    """Marks (a dict as in the text above, or a path) -> Result.

    check=True also measures each mark with a camera solved without it, and widens the stated errors to fit.
    """
    m = _tidy(marks if isinstance(marks, dict) else read(marks))
    prob = _Problem(m)
    if not prob.sizes:
        raise MarksError("nothing here has a known size: add a row, a length, a post with its height, or the camera height")
    need = 5 - len(m["known"])
    if prob.facts < 3:
        raise MarksError("too few marks: add another row or length, best in another direction")
    r = prob.solve()
    cam, miss = _finish(prob, r)
    names = [e[0] for k in ("rows", "lengths", "places", "uprights") for e in m[k]]
    res = Result(cam, miss, sorted(((n, float(np.hypot(*e.T).max())) for n, e in zip(names, prob.misses(r.x))), key=lambda t: -t[1]))
    if prob.facts < need + 1:
        res.notes.append("The marks only just fix the camera, so a wrong click can't be noticed. Add more marks.")
    for n, px in res.worst:
        if px > max(4, 4 * float(np.median([w for _, w in res.worst]))):
            res.notes.append(f"{n} is {px:.0f} px off. Check its points and its real size.")
    if check:
        # Marks side by side confirm each other, so a mark is measured by a camera that never saw it nor its neighbours.
        mid = {k: [cam.to_floor([p[0], p[-1]]) for _, _, p in m[k]] for k in ("rows", "lengths")}
        for kind in mid:
            for i, (name, metres, p) in enumerate(m[kind]):
                own = mid[kind][i]
                long = np.hypot(*(own[1] - own[0]))
                far = {k: [e for j, e in enumerate(m[k]) if (k, j) != (kind, i) and not np.hypot(*(mid[k][j].mean(0) - own.mean(0))) < .8 * long] for k in mid}
                q = _Problem({**m, **far})
                if not q.sizes or q.facts < need + 1:
                    continue
                try:
                    c, _ = _finish(q, q.solve())
                    got, err = c.distance(p[0], p[-1])
                except MarksError:
                    continue
                if np.isfinite(got):
                    res.checks.append((name, metres * (len(p) - 1), got, err))
        if len(res.checks) > 2:
            wide = float(np.sqrt(np.mean([((got - known) / err) ** 2 for _, known, got, err in res.checks])))
            if wide > 1:            # paint is never perfect and no road is quite flat: trust the test, not the theory
                cam.cov = (np.array(cam.cov) * wide ** 2).tolist()
                res.checks = [(n, known, got, err * wide) for n, known, got, err in res.checks]
                if wide > 1.3:
                    res.notes.append(f"The marks disagree {wide:.1f} times more than careful clicks explain. All stated errors are widened to match.")
        if not res.checks:
            res.notes.append("Too few marks to test one against the others.")
    return res
