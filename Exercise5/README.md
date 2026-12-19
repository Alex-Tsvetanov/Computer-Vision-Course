# Exercise 5 (MCSE01): pattern classification, stereo depth, neural networks

Each task is implemented twice, following the OpenCV 4.8 tutorials and the learnopencv article from the exercise page.

```
Exercise5/
├── data/     input images (opencv/samples/data at tag 4.8.0 + generated shapes), shared by both versions
├── models/   DNN models for task 3.1 (gitignored), fetched by py/download_models.sh
├── py/       Python version     (results in py/output/)
└── cpp/      C++ version        (results in cpp/output/)
```

| Task | Python | C++ | Tutorial |
|---|---|---|---|
| 1.1 SVM, linearly separable data | `py/task1_1_svm_linear.py` | `cpp/task1_1_svm_linear.cpp` | [introduction_to_svm](https://docs.opencv.org/4.8.0/d1/d73/tutorial_introduction_to_svm.html) |
| 1.2 SVM, non-linearly separable data, 5 kernels | `py/task1_2_svm_nonlinear.py` | `cpp/task1_2_svm_nonlinear.cpp` | [non_linear_svms](https://docs.opencv.org/4.8.0/d0/dcc/tutorial_non_linear_svms.html) |
| 1.3 PCA, object orientation | `py/task1_3_pca.py` | `cpp/task1_3_pca.cpp` | [introduction_to_pca](https://docs.opencv.org/4.8.0/d1/dee/tutorial_introduction_to_pca.html) |
| 1.4a k-means, 2-D points | `py/task1_4_kmeans_points.py` | `cpp/task1_4_kmeans_points.cpp` | [kmeans.cpp sample](https://docs.opencv.org/4.8.0/d9/dde/samples_2cpp_2kmeans_8cpp-example.html) |
| 1.4b k-means, colour quantization | `py/task1_4_kmeans_quantization.py` | `cpp/task1_4_kmeans_quantization.cpp` | [py_kmeans_opencv](https://docs.opencv.org/4.8.0/d1/d5c/tutorial_py_kmeans_opencv.html) |
| 1.5 Independent task: classify objects by their contour parameters | `py/task1_5_contour_classifier.py` | `cpp/task1_5_contour_classifier.cpp` | [contour properties](https://docs.opencv.org/4.8.0/d1/d32/tutorial_py_contour_properties.html), [ml SVM](https://docs.opencv.org/4.8.0/d1/d2d/classcv_1_1ml_1_1SVM.html), [ml KNearest](https://docs.opencv.org/4.8.0/dd/de1/classcv_1_1ml_1_1KNearest.html) |
| 2. Epipolar geometry and depth with StereoBM / StereoSGBM | `py/task2_stereo_depth.py` | `cpp/task2_stereo_depth.cpp` | [learnopencv: epipolar geometry and stereo vision](https://learnopencv.com/introduction-to-epipolar-geometry-and-stereo-vision) |
| 3.1a DNN image classification (GoogLeNet) | `py/task3_1_dnn_classification.py` | `cpp/task3_1_dnn_classification.cpp` | [dnn_googlenet](https://docs.opencv.org/4.8.0/d5/de7/tutorial_dnn_googlenet.html) |
| 3.1b DNN object detection (YOLOv4-tiny) | `py/task3_1_dnn_yolo.py` | `cpp/task3_1_dnn_yolo.cpp` | [dnn_yolo](https://docs.opencv.org/4.8.0/da/d9d/tutorial_dnn_yolo.html) |
| 3.2–3.4 TensorFlow Playground, Teachable Machine, ConvNetJS | – | – | [below](#tasks-32-34-browse-only) |

Every program takes an optional image path (a file name from `data/` or any path) and `--headless`.
Without `--headless` it opens OpenCV windows as in the tutorials (1.4a: any key = next random data set, ESC = quit;
2: trackbars for the StereoBM parameters and click-to-read disparity/depth). In both modes the results are saved to
`output/`. The C++ programs take the same options as the Python scripts.

## Models (task 3.1)

```bash
py/download_models.sh        # into models/ (gitignored), ~75 MB, SHA-1 checked
```

| Model | Files | Source |
|---|---|---|
| GoogLeNet (BVLC, Caffe, ImageNet 1000 classes) | `bvlc_googlenet.caffemodel` (51 MB), `bvlc_googlenet.prototxt`, `classification_classes_ILSVRC2012.txt` | dl.caffe.berkeleyvision.org, opencv_extra 4.8.0, opencv 4.8.0 samples |
| YOLOv4-tiny (Darknet, COCO 80 classes) | `yolov4-tiny.weights` (23 MB), `yolov4-tiny.cfg`, `object_detection_classes_yolov4.txt` | AlexeyAB/darknet release, opencv 4.8.0 samples |

The URLs and SHA-1 sums are the ones in `samples/dnn/models.yml` of OpenCV 4.8.0. `yolov8n.onnx` is not published
as a release asset by Ultralytics (it has to be exported from the `.pt` with the `ultralytics` package), so the
Darknet YOLOv4-tiny, which OpenCV 4.8 reads directly with `cv.dnn.readNetFromDarknet`, is used instead.

## Python

```bash
cd py
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
# or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python task1_2_svm_nonlinear.py       # five windows, press any key to exit
.venv/bin/python task2_stereo_depth.py          # move the trackbars, click the disparity map
.venv/bin/python generate_shapes.py             # re-create the task 1.5 images in data/ (deterministic)
./run_all.sh                                    # every task headless into py/output/
```

## C++

The C++ programs use OpenCV 4.8.0 from `third_party/opencv` at the repository root, built as described in
[Exercise 1](../Exercise1/README.md#opencv-480-for-c) but with the modules core, imgproc, imgcodecs, highgui,
videoio, video, features2d, flann, calib3d, objdetect, ml, dnn, stitching, photo, shape (this exercise needs
ml, calib3d, features2d and dnn).

```bash
cd cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
build/task1_2_svm_nonlinear                     # interactive
build/task1_5_contour_classifier ../data/pic1.png --invert --thresh 0
./run_all.sh                                    # build + run every task headless into cpp/output/
```

## Results of tasks 1.1–1.4, 2 and 3

| Task | Input | Result |
|---|---|---|
| 1.1 Linear SVM | 4 points | 3 support vectors (501, 10), (255, 10), (501, 255); `task1_1_svm_linear.png` |
| 1.2 Non-linear SVM | 2 × 100 random points, 10% overlapping | training accuracy, see the table below; `task1_2_svm_<kernel>.png` |
| 1.3 PCA | `pca_test1.jpg` | 6 objects; the five parallel ones at −9.7° to −14.9° (label −76° to −81°), the vertical one at 86.5° (label −176°) |
| 1.4a k-means points | 3 random data sets | 4, 5 and 2 clusters found; every center within 4 px of the true one, except round 2 where two overlapping clusters 33 px apart are split differently (centers off by 10–12 px) |
| 1.4b colour quantization | `home.jpg` | RMS colour error 61.4 (K = 2), 36.5 (K = 4), 22.4 (K = 8); `task1_4_home_k{2,4,8}.png` |
| 2. Stereo | `aloeL.jpg`, `aloeR.jpg` (1282×1110) | see below |
| 3.1a GoogLeNet | `squirrel_cls.jpg`, `fruits.jpg` | fox squirrel 53.5% (then titi 33.4%); lemon 97.4% (then orange 2.3%) – about 21–28 ms per image |
| 3.1b YOLOv4-tiny | `messi5.jpg`, `fruits.jpg` | messi5: sports ball 0.94, three persons 0.62 / 0.59 / 0.56 (the player and two spectators); fruits: one "orange" 0.69 (it is the lemon half; the orange half is missed) – about 35–60 ms |

Task 1.2, C = 10 for every kernel, features scaled to [0, 1]:

| Kernel | gamma | coef0 | Support vectors | Training accuracy |
|---|---|---|---|---|
| LINEAR | – | – | 26 | 97.5% |
| RBF | 10 | – | 23 | 98.0% |
| SIGMOID | 1 | −1 | 28 | 95.5% |
| CHI2 | 10 | – | 24 | 99.0% |
| INTER | – | – | 24 | 99.0% |

The 10% of points in the middle strip (x between 0.4 and 0.6 of the width) are mixed, so no kernel can be 100% correct
without overfitting; the linear one separates the two big groups with a straight line, RBF/CHI2/INTER bend the border
around some of the mixed points. Changes from the tutorial: the data comes from `cv.randu` after
`cv.setRNGSeed(100)` (identical in Python and C++; the Python tutorial uses an unseeded `np.random`), the coordinates are
divided by 512 before training (RBF/SIGMOID/CHI2 depend on the scale of the features, CHI2 needs them non-negative),
and all kernels use C = 10 instead of the tutorial's C = 0.1 for LINEAR only. With `gamma = 10` for SIGMOID the
accuracy drops below 50%, so gamma and coef0 were picked by hand from a small grid.

Task 2 (`task2_stereo_depth`):

- Epipolar geometry: SIFT finds 23250 / 23518 keypoints, 6686 matches pass the ratio test, and 5846 of them are
  inliers of the fundamental matrix (LMEDS). The pair is already rectified, so the epipolar lines are horizontal
  (largest deviation 0.88°) and matching points have the same y (median difference 0.10 px). Output `task2_epilines.png`.
- Disparity, 224 disparities, compared with the ground truth `aloeGT.png` (true disparities 0–211 px):

  | | Block | Coverage | Error > 1 px | Error > 2 px | Mean abs. error |
  |---|---|---|---|---|---|
  | StereoBM (gray) | 15 | 62.3% | 7.6% | 3.9% | 2.65 px |
  | StereoSGBM (colour) | 5 | 72.5% | 8.8% | 4.0% | 1.49 px |

  Coverage = valid pixels / pixels with known ground truth; the left 224 columns can never be matched and
  occluded regions are rejected by the left–right check. SGBM fills more of the image (the plain wall and the pot),
  BM leaves holes in textureless areas and its errors are larger where it does answer.
- Depth: `Z = f · B / d`. The focal length and baseline of the pair are not part of the sample data, so the depth map
  `task2_depth_sgbm.png` is relative (1/d, near = red, far = blue); `--focal` (px) and `--baseline` (mm) give
  millimetres. This is the same step as in the article, where the constant `f · B` is fitted from objects at known
  distances.

## Task 1.5

```
data/shapes_train.png + labels ─┐
                                ├→ threshold → external contours → 8 contour parameters → feature set
input image ────────────────────┘     → normalise (training mean / std) → RBF SVM and KNN (k = 3) → class
```

The contour parameters are the ones from Exercise 2 task 4 (the same `object_properties` function, plus the
perimeter): **area, length (perimeter), aspect ratio, extent, solidity, equivalent diameter, orientation, mean
intensity**. Classes: circle, ellipse, triangle, square, rectangle, hexagon, star.

Data (`py/generate_shapes.py`, fixed seeds, the generated files are committed in `data/`):

| Image | Objects | What varies |
|---|---|---|
| `shapes_train.png` (+ `_labels.csv`) | 105, 15 per class | size (radius 22–50 px), rotation 0–360°, colour (gray ≥ 60), position; triangle vertices ±12°, star inner radius 0.38–0.5, ellipse and rectangle side ratio 0.15–0.75 |
| `shapes_test.png` (+ `_labels.csv`) | 56, 8 per class | the same, other seed |
| `shapes_test_hard.jpg` (+ `_labels.csv`) | 56, 8 per class | radius 12–64 px (outside the training range), Gaussian blur, noise σ = 8, JPEG; threshold 40 |

The label CSV has one row per shape (class, x, y); the program assigns it to the contour that contains (x, y).

**Rotation-dependent and other non-shape features.** Area, length and equivalent diameter only measure the size,
which is random; orientation is random; mean intensity is the colour, also random. Aspect ratio and extent of the
upright bounding rectangle (`cv.boundingRect`) change when the object turns: a square turned by 45° has extent 0.5,
like a triangle, and a turned rectangle can have aspect ratio 1, like a square. So the classifier (`--features
invariant`, default) uses four descriptors that depend only on the shape:

| Feature | Formula | Typical values |
|---|---|---|
| aspect ratio (rotated) | short / long side of `cv.minAreaRect` | ~1 square, circle; 0.86–0.9 hexagon; 0.15–0.75 rectangle, ellipse; 0.77–0.99 triangle |
| extent (rotated) | area / `cv.minAreaRect` area | 0.89–1 square, rectangle; 0.76–0.8 circle, ellipse; 0.74–0.76 hexagon; ~0.51 triangle; 0.36–0.44 star |
| solidity | area / convex hull area | 0.93–0.99 convex shapes; 0.51–0.63 star |
| circularity | (π · equivalent diameter / length)² = 4π · area / length² | 0.88–0.91 circle; 0.81–0.84 hexagon; 0.68–0.78 square; 0.27–0.38 star |

The other two sets are kept for comparison: `raw` = the eight parameters as they are, `upright` = the same four
descriptors but with the upright bounding rectangle (exactly the Exercise 2 aspect ratio and extent).
Each feature is scaled to zero mean and unit variance with the statistics of the training set (otherwise area, in
thousands of px², would dominate the distances). SVM: RBF kernel, C and gamma chosen by `trainAuto` (10-fold
cross-validation on the training set); KNN: k = 3.

```bash
cd py
.venv/bin/python task1_5_contour_classifier.py                                         # shapes_test.png
.venv/bin/python task1_5_contour_classifier.py ../data/shapes_test_hard.jpg --thresh 40
.venv/bin/python task1_5_contour_classifier.py ../data/detect_blob.png
.venv/bin/python task1_5_contour_classifier.py ../data/pic1.png --invert --thresh 0      # black on white, Otsu
```

For each image the program prints the accuracy table (if there is a `_labels.csv`), the confusion matrix and the
per-object table, and writes `task1_5_<image>_objects.csv` (all parameters, SVM, KNN and true class) and
`task1_5_<image>_classified.png` (SVM class on each object; "svm/knn" if they disagree; green = correct,
red = wrong with the true class in brackets, yellow = no ground truth).

Accuracy (identical in Python and C++):

| Features | `shapes_test.png` SVM | KNN | `shapes_test_hard.jpg` SVM | KNN | training image SVM | KNN |
|---|---|---|---|---|---|---|
| raw (8 parameters) | 69.6% | 48.2% | 69.6% | 53.6% | 100% | 73.3% |
| upright (Exercise 2 aspect ratio / extent) | 87.5% | 82.1% | 91.1% | 91.1% | 97.1% | 92.4% |
| **invariant** | **100%** (56/56) | **100%** | **98.2%** (55/56) | **98.2%** | 100% | 100% |

- With the raw parameters the SVM fits the training set (100%) but does not generalise (70%): it learns sizes,
  colours and angles of the 105 training objects. KNN is worse still, as half of its distance comes from
  meaningless features.
- The upright set loses 7–12 points against the invariant one. Its errors (SVM: 7 on the test image, 5 on the hard
  one) are mostly tilted ellipses and rectangles: turned by about 45°, an elongated shape has an upright bounding box
  close to a square, so its aspect ratio and extent no longer tell it apart from other classes.
- The one error on the hard image is a small hexagon (668 px²) that the blur turns into an almost round blob
  (rotated aspect ratio 1.00, circularity 0.83); both classifiers call it a circle.
- `detect_blob.png` (17 objects, no labels): circles, squares and the two thin ellipses (aspect 0.29 and 0.15) are
  classified correctly, the long bars as rectangles. Objects that are not one of the seven classes still get the
  closest class: the cluster of circles → star (solidity 0.70), the ring and the hollow square by their outline
  (circle, square), the notched bar at the bottom → ellipse (KNN: rectangle).
- `pic1.png` (7 objects): the three rectangles (one with white holes, one tilted) and the triangle are right, the
  irregular blob → ellipse, and the two parts of the "?" → star (the hook) and square (the dot). The classifier has
  no "unknown" class, so every object gets one of the seven labels.

## Tasks 3.2–3.4 (browse only)

- **3.2 [TensorFlow Playground](https://playground.tensorflow.org)** – a small fully connected network trained live in
  the browser on 2-D toy data (circle, XOR, Gaussian, spiral). A network without hidden layers draws only a straight
  border, like the linear SVM in 1.2; the circle and XOR sets need a hidden layer or the product/square input
  features, and the spiral needs several layers. The learning rate, activation and regularisation can be changed
  while it trains and the test loss shows when it overfits.
- **3.3 [Teachable Machine](https://teachablemachine.withgoogle.com)** – trains an image (or sound, pose) classifier
  from webcam samples in the browser. It uses transfer learning: a pre-trained MobileNet gives the features and only
  a small classifier on top is trained, which is why a few dozen images per class are enough. The model can be
  exported (TensorFlow.js, TFLite, Keras).
- **3.4 [ConvNetJS](https://cs.stanford.edu/people/karpathy/convnetjs/)** – A. Karpathy's JavaScript library with
  browser demos: a small CNN trained on MNIST and CIFAR-10 with the filters and activations of every layer shown,
  2-D classification like the Playground, and an autoencoder. It shows what the first convolution layer learns
  (edge and colour filters) and how the loss falls during training.

## Python vs C++

Both `run_all.sh` scripts print the same text for tasks 1.1–1.5 and 2: every support vector and accuracy, the PCA
angles, all k-means centers and colours, all task 1.5 tables and the stereo statistics. All random data comes from
OpenCV's global RNG (`cv.setRNGSeed` + `cv.randu` / `cv.randn` / `cv.randShuffle`, and `kmeans` / `trainAuto` /
LMEDS use it internally), so OpenCV 4.8 (C++) and 4.14 (Python) draw the same numbers. Of the 35 output files,
29 are identical, including all CSVs and every task 1.3–1.5 image. The other 6:

- 1.2 CHI2: one pixel on the decision border differs.
- 2: `task2_epilines.png` – same lines, but OpenCV 4.8 and 4.14 draw anti-aliased lines slightly differently
  (as in Exercise 2, task 3.1). The disparity and depth images are identical.
- 3.1: the class probabilities differ by up to 0.3 percentage points (fox squirrel 53.5% in Python, 53.2% in C++)
  and one YOLO box by 1 px, because the dnn module (resize in `blobFromImage`, layer implementations) changed between
  4.8 and 4.14. The top classes and all detections are the same. Inference times differ from run to run.
