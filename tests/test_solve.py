"""Made-up cameras with a known answer: draw marks through them, add click noise, solve, compare."""
import copy
import json

import numpy as np
import pytest

from floorcal import Camera, MarksError, solve


def camera(rng):
    return Camera(1920, 1080, rng.uniform(900, 2600), np.radians(rng.uniform(18, 65)), np.radians(rng.uniform(-3, 3)), rng.uniform(3, 25), rng.uniform(-.15, .05))


def row(cam, at, turn, n, step, noise, rng, name):
    """A row of marks, moved to a pixel, `turn` radians on the floor."""
    c = cam.to_floor([at])[0]
    k = (np.arange(n) - (n - 1) / 2) * step
    p = cam.to_picture(np.c_[c[0] + k * np.cos(turn), c[1] + k * np.sin(turn)])
    return {"name": name, "spacing": step, "points": (p + rng.normal(0, noise, p.shape)).tolist()}


def scene(seed, noise=.7):
    rng = np.random.default_rng(seed)
    cam = camera(rng)
    step = cam.height / 16
    return cam, {"size": [1920, 1080], "rows": [row(cam, at, t, 8, step, noise, rng, f"row {i}") for i, (at, t) in enumerate([((600, 500), .2), ((1300, 520), 1.7), ((900, 820), .9), ((1200, 850), 2.6)])]}


GRID = np.array([(u, v) for u in range(400, 1600, 200) for v in range(450, 950, 100)], float)


def scale_error(cam, got):
    a, b = [np.hypot(*(c.to_floor(GRID + [30, 0]) - c.to_floor(GRID)).T) for c in (cam, got)]
    return b / a - 1


def test_there_and_back():
    for seed in range(20):
        cam = camera(np.random.default_rng(seed))
        cam.x, cam.y, cam.heading = 3, -2, .7
        assert np.allclose(cam.to_picture(cam.to_floor(GRID)), GRID, atol=1e-4)


def test_sky_is_not_floor():
    cam = Camera(1920, 1080, 1500, np.radians(10), 0, 5)
    assert np.isnan(cam.to_floor([[960, 20]])).all()
    assert np.isfinite(cam.to_floor([[960, 900]])).all()


def test_same_as_opencv():
    cv2 = pytest.importorskip("cv2")
    cam = Camera(1920, 1080, 1500, .6, .03, 8, -.1, 3, -2, .5)
    K, d, R, t = cam.opencv()
    w = np.c_[cam.to_floor(GRID), np.zeros(len(GRID))]
    assert np.allclose(cv2.projectPoints(w, cv2.Rodrigues(R)[0], t, K, d)[0][:, 0], GRID, atol=1e-3)


@pytest.mark.parametrize("seed", range(12))
def test_perfect_clicks_give_the_camera(seed):
    cam, m = scene(seed, 0)
    assert np.abs(scale_error(cam, solve(m, check=False).camera)).max() < .01


def test_noise_and_honest_errors():
    """The error it states must fit the error it makes: over many cameras, 68% inside one sigma."""
    z, e = [], []
    for seed in range(40):
        cam, m = scene(100 + seed)
        got = solve(m, check=False).camera
        s = np.log1p(scale_error(cam, got))
        e.append(np.abs(s).mean())
        a = .5 * np.log(np.abs([np.linalg.det(np.array([cam.to_floor(p + d) - cam.to_floor(p) for d in ([4, 0], [0, 4])])[:, 0]) for p in GRID]))
        b = .5 * np.log(np.abs([np.linalg.det(np.array([got.to_floor(p + d) - got.to_floor(p) for d in ([4, 0], [0, 4])])[:, 0]) for p in GRID]))
        z += list((b - a) / got.error_at(GRID))
    print("typical scale error", np.median(e), "inside one sigma", np.mean(np.abs(z) < 1), "inside two", np.mean(np.abs(z) < 2))
    assert np.median(e) < .02
    assert .5 < np.mean(np.abs(z) < 1) < .9
    assert np.mean(np.abs(z) < 2) > .85


def test_slopes_match_plain_differences():
    from floorcal.solve import _Problem, _tidy
    cam, m = scene(2)
    f = cam.to_floor([[900, 700]])
    m["uprights"] = [{"foot": [900, 700], "top": cam.to_picture(f, 2.0)[0].tolist()}, {"foot": [900, 700], "top": cam.to_picture(f, 1.0)[0].tolist(), "metres": 1}]
    m["places"] = [{"xy": f[0].tolist(), "point": [900, 700]}, {"xy": [0, 9], "point": [950, 650]}]
    p = _Problem(_tidy(m))
    v = p.guess(1, .6)
    J = np.array([(p.residuals(v + d) - p.residuals(v - d)) / 2e-6 for d in np.eye(len(v)) * 1e-6]).T
    assert np.allclose(J, p.slopes(v), rtol=1e-3, atol=1e-2 * np.abs(J).max() / 100)


def test_wrong_click_is_named():
    _, m = scene(3)
    m["rows"][2]["points"][4][0] += 60
    assert any("row 2" in n for n in solve(m, check=False).notes)


def test_wrong_size_shows_in_the_check():
    _, m = scene(3)
    m["rows"][1]["spacing"] *= 1.2
    c = {n: got / known for n, known, got, _ in solve(m).checks}
    assert abs(c["row 1"] - 1 / 1.2) < .05


def test_places_give_the_position():
    cam = Camera(1920, 1080, 1400, .7, .02, 9, -.05, 12, -4, .6)
    m = {"size": [1920, 1080], "places": [{"xy": cam.to_floor([p])[0].tolist(), "point": p} for p in [[300, 400], [1600, 380], [1500, 950], [350, 900], [900, 600], [1000, 800]]]}
    got = solve(m).camera
    assert np.hypot(got.x - 12, got.y + 4) < .15 and abs(got.height - 9) < .15 and abs(got.heading - .6) < .01


def test_posts_and_known_height():
    cam = Camera(1920, 1080, 1500, .5, 0, 6)
    up = []
    for u, v in [(400, 600), (1500, 640), (900, 900), (1200, 500), (600, 820)]:
        f = cam.to_floor([[u, v]])
        up.append({"foot": [u, v], "top": cam.to_picture(f, 2.0)[0].tolist(), "metres": 2.0})
    got = solve({"size": [1920, 1080], "uprights": up, "known": {"height": 6}}).camera
    assert abs(got.tilt - .5) < .01 and abs(got.focal / 1500 - 1) < .02


@pytest.mark.parametrize("change,say", [
    (lambda m: m.pop("size"), "size"),
    (lambda m: m["rows"][0].update(spacing=0), "row 0"),
    (lambda m: m["rows"][0].update(points=[[1, 2]]), "at least 3"),
    (lambda m: m.update(rows=[]), "known size"),
    (lambda m: m.update(rows=m["rows"][:1]), None),
    (lambda m: m.update(known={"fov": 60}), "fov"),
])
def test_bad_marks_say_what_to_change(change, say):
    _, m = scene(1)
    m = copy.deepcopy(m)
    change(m)
    if say is None:                       # one row alone: either refused or openly weak
        try:
            assert solve(m).notes
        except MarksError:
            pass
    else:
        with pytest.raises(MarksError, match=say):
            solve(m)


def test_save_and_load(tmp_path):
    _, m = scene(5)
    (tmp_path / "m.json").write_text(json.dumps(m))
    a = solve(tmp_path / "m.json").camera
    a.save(tmp_path / "c.json")
    b = Camera.load(tmp_path / "c.json")
    assert np.allclose(a.to_floor(GRID), b.to_floor(GRID)) and np.allclose(a.error_at(GRID), b.error_at(GRID))


def test_neighbours_do_not_confirm_each_other():
    """Two rows with the same wrong step side by side must not make each other look right."""
    rng = np.random.default_rng(7)
    cam = Camera(1920, 1080, 1500, .75, 0, 12)
    rows = [row(cam, at, t, 8, 1.0, .5, rng, n) for n, at, t in (("a", (500, 500), .3), ("b", (1400, 480), 1.6), ("c", (1450, 860), 2.7), ("d", (520, 760), .3), ("d2", (520, 800), .3))]
    for r in rows[3:]:
        r["spacing"] = 1.15
    c = {n: got / known for n, known, got, _ in solve({"size": [1920, 1080], "rows": rows}).checks}
    assert c["d"] < .92 and c["d2"] < .92
