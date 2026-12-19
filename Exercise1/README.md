# Exercise 1 (MCSE01): image I/O, smoothing, edges, thresholding

Each task is implemented twice, following the OpenCV 4.8 tutorials from the exercise page. Where the matching
JS tutorial shows something extra (filter2D, CV_8U vs CV_64F depth, adaptive/Otsu thresholding),
that is included too.

```
Exercise1/
├── data/   sample images from opencv/samples/data (tag 4.8.0), shared by both versions
├── py/     Python version     (results in py/output/)
└── cpp/    C++ version        (results in cpp/output/)
```

| Task | Python | C++ | Tutorial |
|---|---|---|---|
| 1. Load, display and save an image | `py/task1_display_image.py` | `cpp/task1_display_image.cpp` | [display_image](https://docs.opencv.org/4.8.0/db/deb/tutorial_display_image.html) |
| 2. Smoothing filters (box, Gaussian, median, bilateral, filter2D) | `py/task2_smoothing.py` | `cpp/task2_smoothing.cpp` | [blur](https://docs.opencv.org/4.8.0/dc/dd3/tutorial_gausian_median_blur_bilateral_filter.html), [js filtering](https://docs.opencv.org/4.8.0/dd/d6a/tutorial_js_filtering.html) |
| 3. Sobel edges | `py/task3_sobel.py` | `cpp/task3_sobel.cpp` | [sobel](https://docs.opencv.org/4.8.0/d2/d2c/tutorial_sobel_derivatives.html), [js gradients](https://docs.opencv.org/4.8.0/da/d85/tutorial_js_gradients.html) |
| 4. Laplace edges | `py/task4_laplace.py` | `cpp/task4_laplace.cpp` | [laplace](https://docs.opencv.org/4.8.0/d5/db5/tutorial_laplace_operator.html) |
| 5. Canny edges (trackbar) | `py/task5_canny.py` | `cpp/task5_canny.cpp` | [canny](https://docs.opencv.org/4.8.0/da/d5c/tutorial_canny_detector.html), [js canny](https://docs.opencv.org/4.8.0/d7/de1/tutorial_js_canny.html) |
| 6. Thresholding (trackbars, adaptive, Otsu) | `py/task6_threshold.py` | `cpp/task6_threshold.cpp` | [threshold](https://docs.opencv.org/4.8.0/db/d8e/tutorial_threshold.html), [js thresholding](https://docs.opencv.org/4.8.0/d7/dd0/tutorial_js_thresholding.html) |
| 7. Independent task: filter → differential operator → threshold = binary image | `py/task7_binary_pipeline.py` | `cpp/task7_binary_pipeline.cpp` | — |

Every program takes an optional image path (a file name from `data/` or any path) and `--headless`.
Without `--headless` it opens OpenCV windows as in the tutorials. In both modes the results are saved to `output/`.
The C++ programs take the same options as the Python scripts.

## Python

```bash
cd py
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
# or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python task5_canny.py            # move the trackbar, press any key to exit
.venv/bin/python task6_threshold.py ../data/stuff.jpg
./run_all.sh                               # every task headless into py/output/
```

## C++

### OpenCV 4.8.0 for C++

Homebrew only offers OpenCV 5.x with ~27 dependencies, so OpenCV 4.8.0 is built from source with only
the modules used in Exercises 1–5 (core, imgproc, imgcodecs, highgui, videoio, video, features2d, flann,
calib3d, objdetect, ml, dnn, stitching, photo, plus `shape` from opencv_contrib). It is installed into
`third_party/opencv` at the repository root (git-ignored), where every exercise uses it. Run from the repository root:

```bash
mkdir -p third_party && cd third_party
curl -sSfL https://github.com/opencv/opencv/archive/refs/tags/4.8.0.tar.gz | tar xz
# libpng 1.6.37 bundled with 4.8.0 wants <fp.h> on macOS; newer libpng dropped this check
sed -i '' 's/ || defined(TARGET_OS_MAC)$//' opencv-4.8.0/3rdparty/libpng/pngpriv.h
# the shape module (Exercise 3) lives in opencv_contrib; only that module is used
mkdir -p contrib extra_modules
curl -sSfL https://github.com/opencv/opencv_contrib/archive/refs/tags/4.8.0.tar.gz \
  | tar xz -C contrib opencv_contrib-4.8.0/modules/shape
cp -R contrib/opencv_contrib-4.8.0/modules/shape extra_modules/
cmake -S opencv-4.8.0 -B opencv-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/opencv" \
  -DOPENCV_EXTRA_MODULES_PATH="$PWD/extra_modules" \
  -DBUILD_LIST=core,imgproc,imgcodecs,highgui,videoio,video,features2d,flann,calib3d,objdetect,ml,dnn,stitching,photo,shape \
  -DBUILD_ZLIB=OFF -DENABLE_CCACHE=OFF -DWITH_QUIRC=OFF -DWITH_PROTOBUF=ON -DBUILD_PROTOBUF=ON \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
  -DBUILD_opencv_python3=OFF -DBUILD_JAVA=OFF -DWITH_FFMPEG=OFF -DWITH_OPENEXR=OFF -DWITH_IPP=OFF \
  -DWITH_ITT=OFF -DWITH_OPENCL=OFF -DWITH_EIGEN=OFF -DWITH_TBB=OFF -DWITH_ADE=OFF \
  -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_AVIF=OFF \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build opencv-build -j && cmake --install opencv-build && rm -rf opencv-build
```

`-DBUILD_ZLIB=OFF` uses the macOS system zlib. The bundled one no longer compiles against the current SDK.
If another OpenCV 4.x is already installed, skip this step: `cpp/CMakeLists.txt` falls back to `find_package(OpenCV 4)`.

### Build and run

```bash
cd cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
build/task5_canny                          # interactive, with trackbar
build/task7_binary_pipeline ../data/stuff.jpg --filter median --operator laplace --threshold fixed --value 40
./run_all.sh                               # build + run every task headless into cpp/output/
```

## Task 7

```
input → grayscale → filter (box | gaussian | median | bilateral)
      → operator (sobel | scharr | laplace) → |gradient| as 8-bit
      → threshold (fixed | otsu | adaptive) → binary image
```

```bash
cd py
.venv/bin/python task7_binary_pipeline.py                     # gaussian + sobel + otsu on lena.jpg
.venv/bin/python task7_binary_pipeline.py ../data/stuff.jpg --filter median --operator laplace --threshold fixed --value 40
.venv/bin/python task7_binary_pipeline.py ../data/sudoku.png --filter bilateral --operator scharr --threshold adaptive --value 10
```

The program writes the binary image plus a 2×2 montage (input / filtered / gradient / binary),
and prints the threshold it used and the share of edge pixels.
Results from `run_all.sh`:

- Gaussian k=5 + Sobel + Otsu (T=53) on `lena.jpg`: 11.0% edge pixels
- Median k=5 + Laplace + fixed T=40 on `stuff.jpg`: 0.9%
- Bilateral k=5 + Scharr + adaptive on `sudoku.png`: 25.6%

The Laplacian responds weakly to the gentle edges in `stuff.jpg`, so a low fixed threshold leaves only
thin outlines. Otsu on the Sobel magnitude chooses a threshold that keeps the strong contours in `lena.jpg`.

## Python vs C++

Both `run_all.sh` scripts print the same numbers: Otsu T=124 on `stuff.jpg`, and for task 7
T=53 / 11.0%, 0.9% and 25.6%. Of the 39 output images, 31 are pixel-identical. The other 8 differ by at most 1
gray level in a small fraction of pixels (bilateral, Gaussian and Sobel rounding between OpenCV 4.8 in C++
and 4.14 in Python). In the adaptive-threshold result of task 7 this flips 0.03% of the pixels.
