# Exercise 2 (MCSE01): morphology, contours, Hough transform

Each task is implemented twice, following the OpenCV 4.8 tutorials from the exercise page. Where the matching
JS tutorial shows something extra, that is included too.

```
Exercise2/
├── data/   sample images from opencv/samples/data (tag 4.8.0), shared by both versions
├── py/     Python version     (results in py/output/)
└── cpp/    C++ version        (results in cpp/output/)
```

| Task | Python | C++ | Tutorial |
|---|---|---|---|
| 1.1 Erosion and dilation | `py/task1_1_erosion_dilation.py` | `cpp/task1_1_erosion_dilation.cpp` | [erosion_dilatation](https://docs.opencv.org/4.8.0/db/df6/tutorial_erosion_dilatation.html), [js morphological ops](https://docs.opencv.org/4.8.0/d4/d76/tutorial_js_morphological_ops.html) |
| 1.2 Opening, closing, gradient, top hat, black hat | `py/task1_2_opening_closing.py` | `cpp/task1_2_opening_closing.cpp` | [opening_closing_hats](https://docs.opencv.org/4.8.0/d3/dbe/tutorial_opening_closing_hats.html) |
| 1.3 Hit-or-Miss | `py/task1_3_hit_or_miss.py` | `cpp/task1_3_hit_or_miss.cpp` | [hitOrMiss](https://docs.opencv.org/4.8.0/db/d06/tutorial_hitOrMiss.html) |
| 1.4 Horizontal and vertical lines | `py/task1_4_morph_lines.py` | `cpp/task1_4_morph_lines.cpp` | [morph_lines_detection](https://docs.opencv.org/4.8.0/dd/dd7/tutorial_morph_lines_detection.html) |
| 2.1 Find contours | `py/task2_1_find_contours.py` | `cpp/task2_1_find_contours.cpp` | [find_contours](https://docs.opencv.org/4.8.0/df/d0d/tutorial_find_contours.html), [js contours](https://docs.opencv.org/4.8.0/d5/daa/tutorial_js_contours_begin.html) |
| 2.2 Bounding rectangles and enclosing circles | `py/task2_2_bounding_rects_circles.py` | `cpp/task2_2_bounding_rects_circles.cpp` | [bounding_rects_circles](https://docs.opencv.org/4.8.0/da/d0c/tutorial_bounding_rects_circles.html), [js contour features](https://docs.opencv.org/4.8.0/dc/dcf/tutorial_js_contour_features.html) |
| 2.3 Rotated rectangles and ellipses | `py/task2_3_rotated_rects_ellipses.py` | `cpp/task2_3_rotated_rects_ellipses.cpp` | [bounding_rotated_ellipses](https://docs.opencv.org/4.8.0/de/d62/tutorial_bounding_rotated_ellipses.html) |
| 2.4 Area and perimeter (moments) | `py/task2_4_moments.py` | `cpp/task2_4_moments.cpp` | [moments](https://docs.opencv.org/4.8.0/d0/d49/tutorial_moments.html) |
| 3.1 Hough lines (standard + probabilistic) | `py/task3_1_hough_lines.py` | `cpp/task3_1_hough_lines.cpp` | [hough_lines](https://docs.opencv.org/4.8.0/d9/db0/tutorial_hough_lines.html), [js houghlines](https://docs.opencv.org/4.8.0/d3/de6/tutorial_js_houghlines.html) |
| 3.2 Hough circles | `py/task3_2_hough_circles.py` | `cpp/task3_2_hough_circles.cpp` | [hough_circle](https://docs.opencv.org/4.8.0/d4/d70/tutorial_hough_circle.html), [js houghcircles](https://docs.opencv.org/4.8.0/d3/de5/tutorial_js_houghcircles.html) |
| 4. Independent task: count objects and measure their properties | `py/task4_object_properties.py` | `cpp/task4_object_properties.cpp` | [contour features](https://docs.opencv.org/4.8.0/dd/d49/tutorial_py_contour_features.html), [contour properties](https://docs.opencv.org/4.8.0/d1/d32/tutorial_py_contour_properties.html), [js](https://docs.opencv.org/4.8.0/da/dc1/tutorial_js_contour_properties.html) |

Every program takes an optional image path (a file name from `data/` or any path) and `--headless`.
Without `--headless` it opens OpenCV windows as in the tutorials (trackbars for 1.1, 1.2 and 2.1–2.4).
In both modes the results are saved to `output/`. The C++ programs take the same options as the Python scripts.

## Python

```bash
cd py
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
# or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python task1_2_opening_closing.py     # move the trackbars, press any key to exit
.venv/bin/python task2_1_find_contours.py --thresh 60
./run_all.sh                                    # every task headless into py/output/
```

## C++

The C++ programs use OpenCV 4.8.0 from `third_party/opencv` at the repository root.
Build it once as described in [Exercise 1](../Exercise1/README.md#opencv-480-for-c), which uses the same modules.

```bash
cd cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
build/task1_2_opening_closing                   # interactive, with trackbars
build/task4_object_properties ../data/pic1.png --invert --thresh 0
./run_all.sh                                    # build + run every task headless into cpp/output/
```

## Results of tasks 1–3

| Task | Input | Result |
|---|---|---|
| 1.3 Hit-or-Miss | built-in 8×8 image | one match, at (x, y) = (2, 6) |
| 1.4 Lines | `notes.png` | staff lines in `horizontal.png`; notes without the staff in `smooth_final.png` |
| 2.1 Contours | `HappyFish.jpg`, Canny 100 | 55 contours |
| 2.2–2.4 Bounding shapes, moments | `stuff.jpg`, Canny 100 | 9 contours; per-contour area and length in `task2_4_moments.csv` |
| 3.1 Hough lines | `sudoku.png` | 62 lines (`HoughLines`), 167 segments (`HoughLinesP`) |
| 3.2 Hough circles | `smarties.png` | 12 circles |

## Task 4

```
input → grayscale → threshold (fixed or Otsu, optionally inverted)
      → external contours (smaller than --min-area are ignored) → properties per object
```

| Property | Computed as |
|---|---|
| center | `(m10/m00, m01/m00)` from `cv.moments` |
| aspect ratio | bounding rect width / height |
| extent | contour area / bounding rect area |
| solidity | contour area / convex hull area |
| equivalent diameter | `sqrt(4 · area / π)` |
| orientation | angle of `cv.fitEllipse` (needs at least 5 contour points) |
| mean intensity | mean gray level of the object's own pixels: filled contour AND binary image, so holes are excluded |

```bash
cd py
.venv/bin/python task4_object_properties.py                                    # detect_blob.png, threshold 10
.venv/bin/python task4_object_properties.py ../data/pic1.png --invert --thresh 0 # black on white, Otsu
```

For each image the program prints a table and writes `task4_<image>_objects.csv`, the binary image and an annotated image.
The annotated image shows each object's contour (red), center (blue dot), orientation (blue line) and number.
Objects are numbered top-to-bottom, then left-to-right.

- `detect_blob.png`: **17 objects**. The cluster of overlapping circles is one object (solidity 0.70),
  and the ring and the hollow square each count as one object. The blue ellipse is long and vertical
  (aspect ratio 0.29, orientation 0°). The red gradient bar fades towards black, so its dark bottom falls below
  threshold 10 and is cut off.
- `pic1.png`: **7 objects**. The "?" counts as two (the hook and the dot). The white dots inside the black
  rectangle are holes, so they are excluded from its mean intensity.

## Python vs C++

Both `run_all.sh` scripts print exactly the same text: every contour count, all moments rows, the Hough counts
and both task 4 tables. Of the 44 output files, 38 are identical, including all 4 CSVs and every
morphology and task 4 image. The other 6 differ because the tutorials themselves do things differently:

- 2.1–2.4: the contour colours come from different random number generators (Python `random` vs `cv::RNG`,
  both seeded with 12345). Ignoring colour, 2.1 is identical. In 2.2–2.4 the shapes differ only by rounding,
  because the Python tutorials truncate centres with `int()` / `np.intp` while C++ rounds when it converts
  `Point2f` to `Point`.
- 3.1: the detected lines are identical (same rho/theta, and the `HoughLinesP` image is identical).
  OpenCV 4.8 (C++) and 4.14 (Python) draw the same anti-aliased line endpoints differently.
- 3.2: the C++ tutorial draws the circles anti-aliased and uses `minDist = rows/16`, while the Python one uses
  `rows/8`. Both find the same 12 circles.
