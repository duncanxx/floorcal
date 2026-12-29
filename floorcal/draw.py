"""Pictures that let you judge the result by eye. Needs OpenCV: pip install floorcal[draw]"""
import numpy as np

from .camera import Camera


def _cv2():
    try:
        import cv2
    except ImportError:
        raise SystemExit("drawing needs OpenCV: pip install floorcal[draw]") from None
    return cv2


def seen(cam: Camera, far=None):
    """The part of the floor to show: [x0, y0, x1, y1] in metres. Far floor near the horizon is cut off."""
    g = np.stack(np.meshgrid(np.linspace(0, cam.width, 40), np.linspace(0, cam.height_px, 40)), -1).reshape(-1, 2)
    q = cam.to_floor(g)
    q = q[np.isfinite(q).all(1)]
    q = q[np.hypot(*(q - [cam.x, cam.y]).T) < (far or 8 * cam.height)]
    return [*np.floor(q.min(0)), *np.ceil(q.max(0))]


def grid(cam: Camera, image, step=None, far=None):
    """The picture with a grid on its floor. If the lines lie flat and follow the real ones, the camera is right."""
    cv2 = _cv2()
    out = image.copy()
    x0, y0, x1, y1 = seen(cam, far)
    step = step or next(s for s in (.5, 1, 2, 5, 10, 20, 50, 100) if max(x1 - x0, y1 - y0) / s <= 30)
    fine = np.linspace(0, 1, 200)
    w = max(1, round(cam.width / 1100))
    def line(a, b, big):
        p = cam.to_picture(np.array(a) + fine[:, None] * (np.array(b) - a))
        ok = np.isfinite(p).all(1) & (np.abs(p) < 4 * cam.width).all(1)
        for i in np.flatnonzero(ok[1:] & ok[:-1]):
            cv2.line(out, *[tuple(int(v) for v in p[j].round()) for j in (i, i + 1)], (90, 220, 255) if big else (190, 200, 150), w + big, cv2.LINE_AA)
    for k in range(int(np.ceil(x0 / step)), int(x1 / step) + 1):
        line([k * step, y0], [k * step, y1], k % 5 == 0)
    for k in range(int(np.ceil(y0 / step)), int(y1 / step) + 1):
        line([x0, k * step], [x1, k * step], k % 5 == 0)
    text = f"one square = {step:g} m"
    size = cam.width / 1500
    cv2.putText(out, text, (int(20 * size), int(cam.height_px - 20 * size)), 0, size, (0, 0, 0), int(5 * size) + 1, cv2.LINE_AA)
    cv2.putText(out, text, (int(20 * size), int(cam.height_px - 20 * size)), 0, size, (255, 255, 255), int(2 * size) + 1, cv2.LINE_AA)
    return out


def above(cam: Camera, image, width=1400, far=None):
    """The floor seen from straight above, with the same scale everywhere, and a bar of known length."""
    cv2 = _cv2()
    x0, y0, x1, y1 = seen(cam, far)
    s = width / (x1 - x0)
    h = int((y1 - y0) * s)
    x, y = np.meshgrid(x0 + (np.arange(width) + .5) / s, y1 - (np.arange(h) + .5) / s)
    m = np.nan_to_num(cam.to_picture(np.c_[x.ravel(), y.ravel()]), nan=-1e4).astype("f4").reshape(h, width, 2)
    out = cv2.remap(image, m, None, cv2.INTER_LINEAR, borderValue=(28, 24, 22))
    bar = next(b for b in (100, 50, 20, 10, 5, 2, 1, .5) if b * s < width / 4)
    a, b = (30, h - 30), (30 + int(bar * s), h - 30)
    cv2.line(out, a, b, (0, 0, 0), 9)
    cv2.line(out, a, b, (255, 255, 255), 5)
    cv2.putText(out, f"{bar:g} m", (30, h - 45), 0, 1, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(out, f"{bar:g} m", (30, h - 45), 0, 1, (255, 255, 255), 2, cv2.LINE_AA)
    return out
