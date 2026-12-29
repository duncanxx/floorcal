# floorcal

**Turn the pixels of a fixed camera into metres on the floor.** No checkerboard and no site visit: it uses marks that are already in the picture, such as crossing stripes, floor tiles, parking bays or door frames. And it tells you how wrong it may be.

![A road junction with a 5 metre grid lying on the road](examples/junction/grid.jpg)

The same picture, seen from above:

![The junction from straight above, with a 20 metre bar](examples/junction/above.jpg)

## Who is it for

People who build camera AI: computer vision engineers, students and makers of digital twins.

| Question | In pixels | In metres |
|---|---|---|
| Is a person too close to a forklift? | "The boxes are near each other" | "1.8 m apart" |
| How long is the queue? | "9 people" | "9 people, 7 m" |
| How fast is the car? | cannot say | speed, if you also track the car over time |
| Where is each person on the floor plan? | cannot say | a position on the map |

The numbers in this table are only examples. floorcal does not find people or cars: bring your own detector, and floorcal turns its positions into metres.

You need Python 3.10 or newer, a web browser, one picture from a fixed camera, and at least one real size in that picture. No graphics card.

## Why

A detector gives you boxes in pixels. Speed, distance, queue length, "too close" and digital twins need metres. The usual way is four points and a homography. That works, but nothing tells you when it is wrong, and four points with known places are rare on a real site.

floorcal finds the real camera (height, angle, zoom, lens bend) from any mix of these:

| Mark | You need to know |
|---|---|
| **Row** of things at equal steps on a straight line | the step |
| **Length** on the floor | its length |
| **Post**, door frame, anything upright | nothing, or its height |
| **Known place** | x and y on the floor |

At least one real size is needed.

## Use

```
pip install "floorcal[draw] @ git+https://github.com/duncanxx/floorcal"

floorcal click               # opens a page: open your picture, click the marks, save marks.json
floorcal solve marks.json    # finds the camera, prints the check, saves camera.json
floorcal draw camera.json picture.jpg
floorcal measure camera.json 1250,583 1557,320
```

The click page works offline. Your picture does not leave your computer.

In Python:

```python
from floorcal import Camera, solve

result = solve("marks.json")
camera = result.camera

camera.to_floor([[1250, 583]])            # pixels -> metres. Use the feet of a person, not the middle of the box
camera.to_picture([[10.7, 32.8]], z=1.7)  # metres -> pixels, here 1.7 m above the floor
camera.distance((1250, 583), (1557, 320)) # metres, and the likely error
camera.opencv()                           # K, distortion, R, t for OpenCV
```

## Can you trust it?

`solve` measures each mark with a camera that was solved **without that mark and without its neighbours**. For the junction in `examples/junction` (ten rows of crossing stripes, 1 m apart):

- the worst row is 4.9% off, the typical one about 3%
- a camera solved from all ten rows should do better between the marks. That is not measured: nobody put a tape on that road

If the marks disagree more than careful clicks explain, every stated error is widened to match. In the junction example that is 2.3 times.

With 40 made-up cameras, four rows each and clicks 0.7 pixels off, the scale is typically 0.3% off, and the true error stays inside the stated one 78% of the time (68% would be exact, so it is a little careful).

## Limits

- The floor must be flat. A slope or a kerb gives wrong metres, and nothing warns you.
- The camera must stay still. After it is moved or zoomed, solve again.
- Marks should be spread over the part of the picture you use, in at least two directions. Far from the marks it is guessing.
- Only the simplest lens bend is included. A fisheye picture must be straightened first.
- The middle of the lens is taken as the middle of the picture. Do not use a cropped picture.
- Check the real size of your marks. A wrong size makes everything wrong by the same amount.

## Tests

```
git clone https://github.com/duncanxx/floorcal
cd floorcal
pip install .[test]
pytest            # about half a minute
```

## Picture credit

The example picture was made from the [Multi-view Traffic Intersection Dataset (MTID)](https://doi.org/10.1109/ITSC45102.2020.9294694) by Jensen, Møgelmose and Moeslund, 2020, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: many pictures were combined so that moving cars and people disappear, then a grid was drawn and the view from above was made. The code has its own licence, MIT.
