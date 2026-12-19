# Exercise 4 (MCSE01): local features, panorama stitching, face detection

Each task is implemented twice, following the OpenCV 4.8 tutorials from the exercise page.
SURF, used by several of the feature tutorials, is patented and only in the non-free contrib build, so
SIFT (same family: float descriptors, `NORM_L2`), ORB and AKAZE (binary descriptors, `NORM_HAMMING`) are used instead.

```
Exercise4/
├── data/   input images, ground-truth homography and the two Haar cascades, shared by both versions
├── py/     Python version     (results in py/output/)
└── cpp/    C++ version        (results in cpp/output/)
```

| Task | Python | C++ | Tutorial |
|---|---|---|---|
| 1.1a Harris corner detector | `py/task1_1a_harris.py` | `cpp/task1_1a_harris.cpp` | [harris_detector](https://docs.opencv.org/4.8.0/d4/d7d/tutorial_harris_detector.html) |
| 1.1b Shi-Tomasi corners (`goodFeaturesToTrack`) | `py/task1_1b_shi_tomasi.py` | `cpp/task1_1b_shi_tomasi.cpp` | [good_features_to_track](https://docs.opencv.org/4.8.0/d8/dd8/tutorial_good_features_to_track.html) |
| 1.2a Feature detection (SIFT, ORB, AKAZE) | `py/task1_2a_feature_detection.py` | `cpp/task1_2a_feature_detection.cpp` | [feature_detection](https://docs.opencv.org/4.8.0/d7/d66/tutorial_feature_detection.html) |
| 1.2b Feature description, brute-force matching | `py/task1_2b_feature_description.py` | `cpp/task1_2b_feature_description.cpp` | [feature_description](https://docs.opencv.org/4.8.0/d5/dde/tutorial_feature_description.html) |
| 1.2c FLANN matching with the ratio test | `py/task1_2c_flann_matching.py` | `cpp/task1_2c_flann_matching.cpp` | [feature_flann_matcher](https://docs.opencv.org/4.8.0/d5/d6f/tutorial_feature_flann_matcher.html) |
| 1.2d AKAZE matching | `py/task1_2d_akaze_matching.py` | `cpp/task1_2d_akaze_matching.cpp` | [akaze_matching](https://docs.opencv.org/4.8.0/db/d70/tutorial_akaze_matching.html) |
| 1.2e AKAZE (and ORB) planar tracking | `py/task1_2e_akaze_tracking.py` | `cpp/task1_2e_akaze_tracking.cpp` | [akaze_tracking](https://docs.opencv.org/4.8.0/dc/d16/tutorial_akaze_tracking.html) |
| 1.2f Features2D + homography | `py/task1_2f_feature_homography.py` | `cpp/task1_2f_feature_homography.cpp` | [feature_homography](https://docs.opencv.org/4.8.0/d7/dff/tutorial_feature_homography.html) |
| 1.3 Panorama stitching (`Stitcher`) | `py/task1_3_stitching.py` | `cpp/task1_3_stitching.cpp` | [stitcher](https://docs.opencv.org/4.8.0/d8/d19/tutorial_stitcher.html) |
| 2.1 Face and eye detection (Haar cascades) | `py/task2_1_face_eye_detection.py` | `cpp/task2_1_face_eye_detection.cpp` | [cascade_classifier](https://docs.opencv.org/4.8.0/db/d28/tutorial_cascade_classifier.html) |
| 2.2 Independent task: face anonymization | `py/task2_2_face_anonymize.py` | `cpp/task2_2_face_anonymize.cpp` | [cascade_classifier](https://docs.opencv.org/4.8.0/db/d28/tutorial_cascade_classifier.html), [smoothing](https://docs.opencv.org/4.8.0/dc/dd3/tutorial_gausian_median_blur_bilateral_filter.html) |

Every program takes an optional input path (a file name from `data/` or any path) and `--headless`.
Without `--headless` it opens OpenCV windows as in the tutorials (trackbars for 1.1a and 1.1b, a live window
for the tracking and for video/camera input in 2.1 and 2.2). In both modes the results are saved to `output/`.
The C++ programs take the same options as the Python scripts. Shared code: `py/cvutil.py`, `py/features.py`,
`py/faces.py` and `cpp/common.hpp`, `cpp/features.hpp`, `cpp/faces.hpp`.

## Input data

| File | Source |
|---|---|
| `building.jpg`, `pic3.png`, `box.png`, `box_in_scene.png`, `graf1.png`, `graf3.png`, `H1to3p.xml`, `lena.jpg` | [opencv/samples/data](https://github.com/opencv/opencv/tree/4.8.0/samples/data) at tag 4.8.0 (`graf*` and `H1to3p.xml` are from the [Oxford affine set](https://www.robots.ox.ac.uk/~vgg/data/affine)) |
| `a1.png`–`a3.png`, `s1.jpg`, `s2.jpg`, `boat1.jpg`–`boat3.jpg` | [opencv_extra/testdata/stitching](https://github.com/opencv/opencv_extra/tree/4.8.0/testdata/stitching); the boat photos are downscaled from 3888×2592 to 972×648 |
| `haarcascade_frontalface_alt.xml`, `haarcascade_eye_tree_eyeglasses.xml` | [opencv/data/haarcascades](https://github.com/opencv/opencv/tree/4.8.0/data/haarcascades) at tag 4.8.0 |
| `solvay_conference_1927.jpg` | [Fifth Solvay Conference, 1927](https://commons.wikimedia.org/wiki/File:Solvay_conference_1927.jpg), photo by Benjamin Couprie, **public domain** (Wikimedia Commons), 1920×1389 thumbnail. 29 people. |

## Python

```bash
cd py
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
# or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python task1_1a_harris.py                        # move the threshold trackbar
.venv/bin/python task1_2e_akaze_tracking.py                 # synthetic sequence, live window
.venv/bin/python task1_2e_akaze_tracking.py video.mp4       # select the object with the mouse
.venv/bin/python task1_3_stitching.py a1.png a2.png a3.png
.venv/bin/python task2_1_face_eye_detection.py --camera 0   # as in the tutorial
./run_all.sh                                                # every task headless into py/output/
```

## C++

The C++ programs use OpenCV 4.8.0 from `third_party/opencv` at the repository root, built as described in
[Exercise 1](../Exercise1/README.md#opencv-480-for-c) with these modules:
core, imgproc, imgcodecs, highgui, videoio, features2d, flann, calib3d, objdetect, stitching.

```bash
cd cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
build/task1_1a_harris                                       # interactive, with trackbar
build/task2_2_face_anonymize --method gaussian --shape ellipse
./run_all.sh                                                # build + run every task headless into cpp/output/
```

## Results of tasks 1 and 2.1

| Task | Input | Result |
|---|---|---|
| 1.1a Harris | `building.jpg`, threshold 200 | 19 corners |
| 1.1b Shi-Tomasi | `pic3.png`, maxCorners 23 | 23 corners |
| 1.2a Detection | `box.png` | SIFT 604, ORB 865 (limit 1000), AKAZE 383 keypoints |
| 1.2b Description + BF matching | `box.png` / `box_in_scene.png`, SIFT | 604 + 969 keypoints, 604 matches (one per descriptor, many wrong) |
| 1.2c FLANN + ratio test 0.7 | same | 74 of 604 matches pass |
| 1.2d AKAZE matching | `graf1.png` / `graf3.png` + `H1to3p.xml` | 2418 / 2884 keypoints, 382 matches, 267 inliers (ratio 0.699) |
| 1.2e AKAZE vs ORB tracking | synthetic, 59 frames | AKAZE: 455 matches, 434 inliers, box error 0.20 px; ORB: 225 matches, 189 inliers, box error 0.78 px (max 2.66) |
| 1.2f Homography | `box.png` in `box_in_scene.png`, SIFT, ratio 0.75 | 79 good matches, 74 RANSAC inliers; the box is found at (119, 161) (285, 175) (268, 299) (89, 273) |
| 1.3 Stitching | a1–a3 / s1–s2 / boat1–3 | panoramas 1179×684, 1811×700, 1542×646; s1–s2 in SCANS mode 1814×700 |
| 2.1 Face and eyes | `lena.jpg` | 1 face, 2 eyes |
| 2.1 Face and eyes | `solvay_conference_1927.jpg` | 30 faces (all 29 people + 1 false positive on a collar), 3 eyes (the faces are ~60 px, too small for the eye cascade) |

**AKAZE tracking input.** The tutorial needs a video. Without one, `task1_2e` makes a 60-frame sequence by
warping `graf1.png` with a known homography (the camera rotates by up to 25°, zooms out to 0.7× and tilts),
so the tracked box can be compared with the true one. The object is the box (200, 140, 240, 200) of the first frame.
With a video, give `--bb x,y,w,h` or select the box with the mouse. Every 20th frame, the last frame and an AVI
are saved (AKAZE on top, ORB below, red box when there are at least 100 inliers).

## Task 2.2: face anonymization

```
input → gray + equalizeHist → Haar cascade (frontalface_alt, minNeighbors 5)
      → enlarge each box by 10 % → filter only the face region (rectangle or ellipse) → output
```

| `--method` | What happens to each face region |
|---|---|
| `gaussian` | `GaussianBlur`, kernel `--ksize` (0 = about half the face width) |
| `median` | `medianBlur`, same kernel size |
| `pixelate` (default) | split into `--blocks` × `--blocks` sub-blocks (default 8); each block is replaced by its own mean colour |
| `pixelate_blur` | pixelate, then a Gaussian blur of about one block, which hides the block edges |

Other options: `--shape rect|ellipse`, `--padding`, `--scale-factor`, `--min-neighbors`, `--min-size`, `--cascade`.
The region is filtered on its own, so the blur does not take in pixels from around the face.

```bash
cd py
.venv/bin/python task2_2_face_anonymize.py                                  # solvay_conference_1927.jpg, pixelate 8x8
.venv/bin/python task2_2_face_anonymize.py --method gaussian --shape ellipse
.venv/bin/python task2_2_face_anonymize.py --method pixelate --blocks 4
.venv/bin/python task2_2_face_anonymize.py --camera 0 --method pixelate_blur   # live webcam
.venv/bin/python task2_2_face_anonymize.py some_video.mp4                      # writes output/task2_2_some_video.avi
```

For an image it saves `task2_2_<image>_<method>.png` (the anonymized image) and
`task2_2_<image>_<method>_side_by_side.png` (left: numbered detections, right: result).
For a video or camera the anonymized frames are shown and written to `output/task2_2_<name>.avi`.

- `solvay_conference_1927.jpg`: **29 faces, all 29 people**, no false positives. The tutorial's minNeighbors 3
  (task 2.1) gives 30 detections; 5 removes the false positive on a collar.
- `lena.jpg`: 1 face.
- With 4×4 blocks only the rough brightness of the face is left; 8×8 keeps the rough shape of the
  head. The Gaussian and median filters with a kernel of half the face width remove all detail.

## Python vs C++

Both `run_all.sh` scripts print the same numbers except for timings (FPS, stitching seconds) and RANSAC
inlier counts. Of the 36 output images, 27 are identical, including every task 2.1 and 2.2 image
and all keypoint, brute-force, FLANN and AKAZE matching images. The others differ because the C++ code uses
OpenCV 4.8 and Python uses opencv-python 4.14, or because the tutorials do things differently:

- 1.1b: the circle colours come from different random number generators (Python `random` vs `cv::RNG`), as in the tutorials.
  The 23 corners are the same.
- 1.2e and 1.2f: `findHomography` with RANSAC gives slightly different inlier sets in 4.8 and 4.14
  (1.2f: 74 vs 72 inliers; 1.2e average inliers AKAZE 434 vs 416, ORB 189 vs 170). The mapped boxes are the same,
  and so are the box errors against the ground truth. The tracking frames also show the FPS.
- 1.3: the stitching pipeline changed between 4.8 and 4.14, so the panoramas differ by a few pixels
  (a: 1179×684 vs 1185×686, boat: 1542 vs 1541 wide); they look the same.
