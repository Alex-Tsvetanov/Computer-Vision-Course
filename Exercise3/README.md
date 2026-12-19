# Exercise 3 (MCSE01): segmentation, connected components, object detection

Each task is implemented twice, in Python and in C++, following the OpenCV 4.8 tutorials and articles from the
exercise page. Where a matching JS tutorial or article shows something extra, that is included too.

```
Exercise3/
├── data/   input images and video, shared by both versions
├── py/     Python version     (results in py/output/)
└── cpp/    C++ version        (results in cpp/output/)
```

| Task | Python | C++ | Tutorial |
|---|---|---|---|
| 1.1 Watershed segmentation | `py/task1_1_watershed.py` | `cpp/task1_1_watershed.cpp` | [distance_transform](https://docs.opencv.org/4.8.0/d2/dbd/tutorial_distance_transform.html), [js watershed](https://docs.opencv.org/4.8.0/d7/d1c/tutorial_js_watershed.html) |
| 1.2 Colour segmentation of video frames (HSV, `inRange`) | `py/task1_2_inrange.py` | `cpp/task1_2_inrange.cpp` | [threshold_inRange](https://docs.opencv.org/4.8.0/da/d97/tutorial_threshold_inRange.html), [js colorspaces](https://docs.opencv.org/4.8.0/db/d64/tutorial_js_colorspaces.html) |
| 1.3 Blob detection (`SimpleBlobDetector`) | `py/task1_3_blob_detection.py` | `cpp/task1_3_blob_detection.cpp` | [learnopencv blob detection](https://learnopencv.com/blob-detection-using-opencv-python-c) |
| 1.4 Connected components and filtering by statistics | `py/task1_4_connected_components.py` | `cpp/task1_4_connected_components.cpp` | [connected_components.cpp](https://docs.opencv.org/4.8.0/de/d01/samples_2cpp_2connected_components_8cpp-example.html), [pyimagesearch](https://pyimagesearch.com/2021/02/22/opencv-connected-component-labeling-and-analysis/) |
| 2.1 Template matching (6 methods, mask) | `py/task2_1_template_matching.py` | `cpp/task2_1_template_matching.cpp` | [template_matching](https://docs.opencv.org/4.8.0/de/da9/tutorial_template_matching.html) |
| 2.2 Shape comparison (Shape Context, Hausdorff, Hu moments) | `py/task2_2_shape_matching.py` | `cpp/task2_2_shape_matching.cpp` | [shape_example.cpp](https://docs.opencv.org/4.8.0/d0/d38/modules_2shape_2samples_2shape_example_8cpp-example.html) |
| 2.3 Histogram comparison | `py/task2_3_histogram_comparison.py` | `cpp/task2_3_histogram_comparison.cpp` | [histogram_comparison](https://docs.opencv.org/4.8.0/d8/dc8/tutorial_histogram_comparison.html) |
| 3. Independent task: find a template in an image | `py/task3_find_template.py` | `cpp/task3_find_template.cpp` | [template_matching](https://docs.opencv.org/4.8.0/de/da9/tutorial_template_matching.html), [matchShapes](https://docs.opencv.org/4.8.0/d5/d45/tutorial_py_contours_more_functions.html) |

Every program takes an optional input (a file name from `data/` or any path) and `--headless`.
Without `--headless` it opens OpenCV windows as in the tutorials (trackbars for 1.2, 1.3, 1.4 and 2.1).
In both modes the results are saved to `output/`. The C++ programs take the same options as the Python scripts.

Task 1.2 reads a video, an image or a camera: `task1_2_inrange.py 0` opens camera 0 with the tutorial's six
HSV trackbars. Headless it processes the whole video file `data/smarties.avi`, so no camera is needed.

## Input data

| File | Source |
|---|---|
| `cards.png`, `smarties.png`, `detect_blob.png`, `stuff.jpg`, `imageTextN.png`, `lena_tmpl.jpg`, `tmpl.png`, `mask.png` | `opencv/samples/data` (tag 4.8.0) |
| `coins.jpg`, `Template_Matching_*.jpg`, `Histogram_Comparison_Source_*.jpg` | images of the OpenCV 4.8.0 docs (`doc/js_tutorials/js_assets`, `doc/tutorials/imgproc/histograms/...`) |
| `shape_sample/1.png` … `20.png` | `opencv_contrib/modules/shape/samples/data/shape_sample` (tag 4.8.0) |
| `smarties.avi`, `blobs.png`, `map.png`, `pin.png`, `text_p.png` | made by `py/make_data.py` (deterministic, see below) |

`py/make_data.py` writes:
- `smarties.avi`: 60 MJPG frames (412×356, 15 fps) of `smarties.png` under a slow rotation (±12°), zoom (up to 1.25×) and pan;
- `blobs.png`: one row of black shapes per blob filter (circles of growing size, ellipses of growing elongation,
  polygons with 3–8 corners, concave shapes) and four white circles on a dark panel;
- `map.png` / `pin.png`: a street-map-like image with 8 red location pins and the pin template (see task 3);
- `text_p.png`: the 6×10 px rectangle at (x, y) = (183, 21) of `imageTextN.png`, the letter "p" of "complex" in the first line.

## Python

```bash
cd py
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
# or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python task1_2_inrange.py                  # video with HSV trackbars; q or ESC to exit
.venv/bin/python task1_3_blob_detection.py           # trackbars for every blob filter
.venv/bin/python task3_find_template.py --zoom 2
./run_all.sh                                         # every task headless into py/output/
```

`requirements.txt` installs `opencv-contrib-python`: the shape module of task 2.2
(`createShapeContextDistanceExtractor`, `createHausdorffDistanceExtractor`) is in opencv_contrib.

## C++

The C++ programs use OpenCV 4.8.0 from `third_party/opencv` at the repository root, built as described in
[Exercise 1](../Exercise1/README.md#opencv-480-for-c) but with more modules:
`-DBUILD_LIST=core,imgproc,imgcodecs,highgui,videoio,video,features2d,flann,calib3d,objdetect,ml,dnn,stitching,photo,shape`
and `-DOPENCV_EXTRA_MODULES_PATH` pointing to a folder that holds only `modules/shape` from opencv_contrib 4.8.0.
Exercise 3 needs `core imgproc imgcodecs highgui videoio features2d shape`.
Without FFmpeg, `videoio` reads `smarties.avi` through AVFoundation.

```bash
cd cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
build/task1_2_inrange 0                              # camera 0 with the HSV trackbars
build/task3_find_template map.png --templ pin.png --thresh 0.8 --min-scale 0.6 --max-scale 1.4 --shape-thresh 0.025 --min-area 100
./run_all.sh                                         # build + run every task headless into cpp/output/
```

## Results of tasks 1–2

| Task | Input | Result |
|---|---|---|
| 1.1 Watershed, tutorial pipeline | `cards.png` | 14 markers (distance-transform peaks), 14 segments in `task1_1_tutorial_8_result.png` |
| 1.1 Watershed, JS tutorial pipeline | `coins.jpg` | 24 coins, boundaries in red in `task1_1_markers_8_result.png` |
| 1.2 `inRange` | `smarties.avi`, 60 frames | blue (H 95–130, S, V 100–255) in frame 0: 3 objects, 4.7 % of the frame; mean objects per frame: red 5.42, orange 2.00, green 1.85, blue 3.00, brown 1.53 |
| 1.3 Blob detection | `blobs.png` | 23 blobs with only the area filter (100–20000 px); see the table below |
| 1.4 Connected components | `stuff.jpg`, threshold 100 | 124 components; 3 kept with area 500–10000 px (cap, pencil, lighter) |
| 1.4 Filter by width and height | `blobs.png`, `--min-w 60 --max-h 30` | 20 components; 2 kept: the two flattest ellipses |
| 2.1 Template matching | tutorial images | only `TM_CCOEFF_NORMED` finds the face (best at (143, 82), score 0.67) |
| 2.1 Template matching with a mask | `lena_tmpl.jpg`, `tmpl.png`, `mask.png` | masked `TM_SQDIFF` and `TM_CCORR_NORMED` find the pasted sign at (192, 191) / (192, 192); the unmasked methods do not |
| 2.2 Shape comparison | `shape_sample`, `--all` (each of the 20 shapes against the other 19) | best match is the pair partner: Shape Context 19/20, Hausdorff 4/20, Hu moments 5/20 |
| 2.3 Histogram comparison | tutorial images | Correlation base–half 0.880, base–test1 0.205, base–test2 0.066 (full table below) |

**1.2.** The default `--low`/`--high` range is the blue one; headless also runs five colour presets and saves, for
frames 0, 30 and 59, the frame, the mask, the masked frame and a map of all presets (`*_presets.png`).
Red needs two ranges because its hue wraps around 0/180. The lower, shaded half of the orange
smarties has hue 0–4, the same as the red ones, so it is counted as red: `inRange` on hue alone cannot
separate them, which is why red has 6 objects for 5 red smarties.

**1.3.** One experiment per filter on `blobs.png` (image `task1_3_blobs_<n>_<filter>.png`):

| Experiment | Blobs | What is filtered out |
|---|---|---|
| default parameters | 12 | light circles (`blobColor` 0), the largest circle (`maxArea` 5000), the concave shapes (`minConvexity` 0.95), the two most elongated ellipses (`minInertiaRatio` 0.1) |
| learnopencv parameters (area > 1500, circularity > 0.1, convexity > 0.87, inertia > 0.01) | 12 | the two small circles, the light circles, the concave shapes, and the largest circle (`maxArea` stays 5000) |
| area 1500–20000 | 20 | the two smallest black circles and the smallest light circle |
| circularity ≥ 0.8 | 14 | triangle, square, the three more elongated ellipses, all concave shapes |
| convexity ≥ 0.95 | 19 | star, pac-man, crescent, plus sign |
| inertia ratio ≥ 0.5 | 19 | the three more elongated ellipses and the crescent |
| color = 0 / 255 | 19 / 4 | dark blobs only / the four light circles only |

The smallest circle (radius 8 px) also passes `convexity < 0.95`: at that size the pixel staircase lowers its convexity.

**2.1.** The tutorial's template is not a pixel-exact crop of its source image (both were rescaled for the docs),
so the plain correlation and squared-difference methods jump around the image and only `TM_CCOEFF_NORMED`
lands on the face. As in the tutorial, the mask is passed only to `TM_SQDIFF` and `TM_CCORR_NORMED`.

**2.3.**

| Method | Perfect | Base–Half | Base–Test 1 | Base–Test 2 |
|---|---|---|---|---|
| Correlation (higher = more similar) | 1.0000 | 0.8804 | 0.2046 | 0.0658 |
| Chi-Square (lower) | 0.0000 | 4.6829 | 2697.98 | 4763.80 |
| Intersection (higher) | 18.8947 | 13.0220 | 5.4409 | 2.5817 |
| Bhattacharyya (lower) | 0.0000 | 0.2379 | 0.6798 | 0.8737 |

## Task 3

Find every occurrence of a template in an image, with two methods:

```
template matching:  grayscale → matchTemplate (TM_CCOEFF_NORMED) at every scale in --min-scale..--max-scale
                    → every position with score ≥ --thresh → non-maximum suppression (IoU ≤ --nms) over all scales
contour matching:   Otsu threshold of the template, applied to template and image (object = the side the
                    template's border is not on) → outer contours ≥ --min-area px
                    → matchShapes(template contour, contour, CONTOURS_MATCH_I1) ≤ --shape-thresh
```

Template matching finds only the copies in the same orientation, at the tried scales. Hu moments do not change
with translation, scale or rotation, so contour matching also finds rotated copies, but it needs objects that
binarize cleanly into separate blobs. With `--method both` (the default) a contour match counts as a new object
only if its centroid is not inside a template-matching box.

The program prints a table of the matches and writes `task3_<image>_matches.csv`, `task3_<image>_tm.png`
(green boxes), `task3_<image>_contours.png` (magenta contours), `task3_<image>_result.png` (both) and
`task3_<image>_binary.png` (the binarized image used for contour matching).

**Letter in a text** (`imageTextN.png`, template `text_p.png`, the "p" of "complex"):

```bash
.venv/bin/python task3_find_template.py --zoom 2
```

Template matching finds **27 matches, all 27 letters "p"** of the text. The weakest true "p" scores 0.808, and the
best other letter, a "b", scores 0.786, so the 0.8 threshold separates them, though with little margin.
Contour matching finds nothing here: the letters are about 7 px high, they touch their neighbours after binarization
and the template contour has an area of 2 px, so Hu moments carry no useful information at this size.

**Location pins on a map** (`map.png`, template `pin.png`):

```bash
.venv/bin/python task3_find_template.py map.png --templ pin.png --thresh 0.8 --min-scale 0.6 --max-scale 1.4 \
    --shape-thresh 0.025 --min-area 100
```

`map.png` has 8 pins: 3 at the template size, 3 scaled (0.65×, 0.75×, 1.3×) and 2 rotated (35° and −60°, one also 1.15×),
plus red distractors of the same colour (two dots, a square, an ellipse, a flag), street names and roads.

| Method | Found | Notes |
|---|---|---|
| template matching, scales 0.6–1.4 | 6 of 8 | every upright pin, at scale 0.7, 0.8, 1.0 or 1.3, score 0.94–0.996; 250 candidates ≥ 0.8 reduced to 6 by NMS |
| contour matching | 8 of 8 | I1 distance 0.008–0.022 for the pins; closest distractor: the ellipse, 0.030 |
| combined | **8 objects** | 6 by template matching + the 2 rotated pins by contour matching only |

The rotated pins score only about 0.73 in template matching, so a threshold of 0.7 would also find them, but
then the margin to false matches is small. For contour matching the margin is small too
(0.022 for the smallest pin against 0.030 for the ellipse): Hu moments describe the overall
elongation well but barely tell a teardrop from an ellipse.

Files for submission: input `data/map.png` and `data/imageTextN.png`, templates `data/pin.png` and `data/text_p.png`,
results `py/output/task3_map_result.png` and `py/output/task3_imageTextN_result.png`.

## Python vs C++

Both `run_all.sh` scripts print the same text except for two numbers: the red share in frame 59 of the video
(7.0 % vs 7.1 %) and the raw masked `TM_SQDIFF` value of 2.1 (9.03697e+07 vs 9.03698e+07, float rounding).
Of the 86 output files, 67 are identical, including every task 1.3, 1.4, 2.2 and 3 output. The tutorials colour segments
randomly; here both versions use the same fixed palette (`cvutil.colors` / `ex3::colors`) so the images can be compared.
The other 19 differ:

- 1.2 (12 images): Python reads the video with FFmpeg, C++ (built without FFmpeg) with AVFoundation, and the
  two decode the MJPG frames slightly differently, so some edge pixels flip between masks. The object counts are equal.
- 1.1 markers (2 images): the Python tutorial converts the marker image with `astype(uint8)`, which wraps around
  (marker 255 × 10, and the watershed boundary −1 becomes 255), while the C++ tutorial's `convertTo` saturates.
  The final segmentations are identical.
- 2.1 `TM_SQDIFF` and `TM_SQDIFF_NORMED` (4 images): the normalized match maps differ by 1 gray level at a few pixels,
  float rounding between OpenCV 4.8 (C++) and 4.14 (Python).
- 2.3: Chi-Square base–test values differ in the 5th decimal place, for the same reason.
