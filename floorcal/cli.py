"""floorcal click | solve | measure | draw"""
import argparse
import sys
import webbrowser
from pathlib import Path

import numpy as np

from .camera import Camera
from .solve import MarksError, solve


def _pixel(t):
    try:
        u, v = map(float, t.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f'"{t}" is not a pixel: write it as 640,360') from None
    return u, v


def report(r):
    c = r.camera
    print(f"camera  {c.height:.2f} m high, looks {np.degrees(c.tilt):.1f} degrees down, {2 * np.degrees(np.arctan(c.width / 2 / c.focal)):.0f} degrees wide")
    print(f"clicks  typically {r.miss:.1f} px from the solved marks")
    if r.checks:
        print("check   each mark measured by a camera solved without it and its neighbours:")
        for n, known, got, err in r.checks:
            print(f"        {n:<36} real {known:7.2f} m   measured {got:7.2f} m   {100 * (got / known - 1):+5.1f}%   (expected error {100 * err / known:.1f}%)")
    for n in r.notes:
        print("note   ", n)


def main(argv=None):
    p = argparse.ArgumentParser(prog="floorcal", description="Turn the pixels of a fixed camera into metres on the floor.")
    s = p.add_subparsers(dest="do", required=True)
    s.add_parser("click", help="open the page where you click the marks (works offline)")
    a = s.add_parser("solve", help="marks.json -> camera.json")
    a.add_argument("marks")
    a.add_argument("-o", "--out", default="camera.json")
    a = s.add_parser("measure", help="metres for pixels: one gives its place, two also the distance")
    a.add_argument("camera")
    a.add_argument("pixel", type=_pixel, nargs="+", help="for example 640,360")
    a = s.add_parser("draw", help="a grid on the picture, and the floor from above")
    a.add_argument("camera")
    a.add_argument("picture")
    a.add_argument("-o", "--out", default=".", help="folder")
    a.add_argument("--far", type=float, help="show the floor up to this many metres away")
    a = p.parse_args(argv)
    try:
        if a.do == "click":
            page = Path(__file__).with_name("click.html")
            print(page)
            webbrowser.open(page.as_uri())
        elif a.do == "solve":
            r = solve(a.marks)
            report(r)
            r.camera.save(a.out)
            print("saved  ", a.out)
        elif a.do == "measure":
            c = Camera.load(a.camera)
            for px, q in zip(a.pixel, c.to_floor(a.pixel)):
                print(f"{px[0]:g},{px[1]:g}  " + (f"x {q[0]:.2f} m  y {q[1]:.2f} m" if np.isfinite(q).all() else "is above the horizon, not on the floor"))
            for i in range(len(a.pixel) - 1):
                d, e = c.distance(a.pixel[i], a.pixel[i + 1])
                if np.isfinite(d):
                    print(f"distance {d:.2f} m, likely within {2 * e:.2f} m")
        else:
            from .draw import _cv2, above, grid
            cv2 = _cv2()
            c = Camera.load(a.camera)
            img = cv2.imdecode(np.fromfile(a.picture, "u1"), 1)
            if img is None or img.shape[1::-1] != (c.width, c.height_px):
                raise MarksError(f"{a.picture} must be a picture of {c.width} x {c.height_px} pixels, like the one the marks were clicked on")
            Path(a.out).mkdir(parents=True, exist_ok=True)
            for n, i in (("grid.jpg", grid(c, img, far=a.far)), ("above.jpg", above(c, img, far=a.far))):
                cv2.imencode(".jpg", i, [1, 88])[1].tofile(Path(a.out) / n)
                print("saved  ", Path(a.out) / n)
    except (MarksError, OSError, ValueError) as e:
        print("floorcal:", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
