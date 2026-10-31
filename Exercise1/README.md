# Exercise 1 (MCSE01): image I/O, smoothing, edges, thresholding

These are Python ports of the OpenCV 4.8 tutorials from the exercise page. Where the matching
JS tutorial shows something extra (filter2D, CV_8U vs CV_64F depth, adaptive/Otsu thresholding),
that is included too.

| Task | Script | Tutorial |
|---|---|---|
| 1. Load, display and save an image | `task1_display_image.py` | [display_image](https://docs.opencv.org/4.8.0/db/deb/tutorial_display_image.html) |
| 2. Smoothing filters (box, Gaussian, median, bilateral, filter2D) | `task2_smoothing.py` | [blur](https://docs.opencv.org/4.8.0/dc/dd3/tutorial_gausian_median_blur_bilateral_filter.html), [js filtering](https://docs.opencv.org/4.8.0/dd/d6a/tutorial_js_filtering.html) |
| 3. Sobel edges | `task3_sobel.py` | [sobel](https://docs.opencv.org/4.8.0/d2/d2c/tutorial_sobel_derivatives.html), [js gradients](https://docs.opencv.org/4.8.0/da/d85/tutorial_js_gradients.html) |
| 4. Laplace edges | `task4_laplace.py` | [laplace](https://docs.opencv.org/4.8.0/d5/db5/tutorial_laplace_operator.html) |
| 5. Canny edges (trackbar) | `task5_canny.py` | [canny](https://docs.opencv.org/4.8.0/da/d5c/tutorial_canny_detector.html), [js canny](https://docs.opencv.org/4.8.0/d7/de1/tutorial_js_canny.html) |
| 6. Thresholding (trackbars, adaptive, Otsu) | `task6_threshold.py` | [threshold](https://docs.opencv.org/4.8.0/db/d8e/tutorial_threshold.html), [js thresholding](https://docs.opencv.org/4.8.0/d7/dd0/tutorial_js_thresholding.html) |
| 7. Independent task: filter → differential operator → threshold = binary image | `task7_binary_pipeline.py` | — |

## Setup

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

(or `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`)

The sample images in `data/` come from `opencv/samples/data` (tag 4.8.0).

## Running

Interactive, with OpenCV windows like in the tutorials:

```bash
.venv/bin/python task5_canny.py            # move the trackbar, press any key to exit
.venv/bin/python task6_threshold.py data/stuff.jpg
```

To run every task without opening windows (results are written to `output/`):

```bash
./run_all.sh
```

Every script takes an optional image path and `--headless`. In both modes the results are saved to `output/`.

## Task 7

```
input → grayscale → filter (box | gaussian | median | bilateral)
      → operator (sobel | scharr | laplace) → |gradient| as 8-bit
      → threshold (fixed | otsu | adaptive) → binary image
```

```bash
.venv/bin/python task7_binary_pipeline.py                     # gaussian + sobel + otsu on lena.jpg
.venv/bin/python task7_binary_pipeline.py data/stuff.jpg --filter median --operator laplace --threshold fixed --value 40
.venv/bin/python task7_binary_pipeline.py data/sudoku.png --filter bilateral --operator scharr --threshold adaptive --value 10
```

The script writes the binary image plus a 2×2 montage (input / filtered / gradient / binary),
and prints the threshold it used and the share of edge pixels.
Results from `run_all.sh`:

- Gaussian k=5 + Sobel + Otsu (T=53) on `lena.jpg`: 11.0% edge pixels
- Median k=5 + Laplace + fixed T=40 on `stuff.jpg`: 0.9%
- Bilateral k=5 + Scharr + adaptive on `sudoku.png`: 25.6%

The Laplacian responds weakly to the gentle edges in `stuff.jpg`, so a low fixed threshold leaves only
thin outlines. Otsu on the Sobel magnitude chooses a threshold that keeps the strong contours in `lena.jpg`.
