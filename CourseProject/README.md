# Course project: AR chess analyzer

A webcam watches a real chessboard. The app finds the board, follows the game move by move, and
draws the engine's best move as an arrow on the live video, lined up with the real board.

```
CourseProject/
├── app.py               live app (webcam, video file, or --source synthetic)
├── archess/
│   ├── detect.py        entry point: square-lattice detector, Hough as fallback
│   ├── board_quads.py   dark squares → lattice growing → board window → X-corner refinement
│   ├── board_detect.py  Canny → Hough → line families → lattice search (first version, baseline)
│   ├── orientation.py   which corner is a8 (occupancy pattern, piece brightness, square parity)
│   ├── geometry.py      board coordinates, warping, square crops
│   ├── occupancy.py     empty / occupied per square (morphological gradient + std, calibrated)
│   ├── moves.py         occupancy change → legal move (python-chess), tie-break by appearance change
│   ├── tracker.py       motion gate (frame differencing) + game state
│   ├── engine.py        Stockfish in a background thread
│   ├── overlay.py       grid, highlights, arrow through the inverse homography
│   ├── pieces.py        piece recognition: HOG + SVM (CNN: TODO)
│   └── synthetic.py     generated frames with ground truth, for tests and camera-free demos
├── tools/               eval_chessred.py, make_synthetic.py, collect_dataset.py, train_hog_svm.py
└── tests/               end-to-end tests on synthetic frames
```

## Which lectures each stage uses

| Stage | Methods | Lecture |
|---|---|---|
| Preprocessing | CLAHE, Gaussian blur | 2 |
| Board edges | Canny | 3 |
| Dark squares | adaptive threshold, contours, polygon approximation | 4 |
| Changed squares, hand in view | frame differencing, region change | 4 |
| Separating touching squares | multi-scale erosion | 5 |
| Occupancy features | morphological gradient | 5 |
| Grid lines (baseline detector) | standard Hough transform, k-means on (cos 2θ, sin 2θ) | 6 |
| Empty vs occupied | texture (grey-level std, gradient energy) | 7 |
| Board lattice, top-down view, AR overlay | homography (RANSAC), sub-pixel X-corners, perspective warp and its inverse | 8 |
| Piece recognition | template matching (planned) | 9 |
| Piece recognition | HOG + SVM | 10 |
| Piece recognition | small CNN via `cv.dnn` (planned) | 11 |

**How the board is found.** The dark squares are found as regions: adaptive threshold, erosion at
three strengths to split squares that touch at the corners or touch a dark frame, then contours
approximated by quadrilaterals. Every quad is tried as a seed. It is mapped to a unit cell, and
the model grows outwards: the centres of the other dark squares must land on lattice cells of the
right checkerboard parity, and the homography is refit as more squares join. The seed explaining
the most squares wins. Carpet tiles or stray blobs only form their own, smaller lattice. Next,
the 8×8 window is chosen where cells alternate dark/light with their neighbours: the margin
around a board doesn't alternate, whether it is white paper or dark wood. Finally all squares'
corners and the 49 inner X-corners (sub-pixel) refine the homography.

The first version found the grid lines with Hough instead. On real photos wood grain and other
background lines won the vote, and it found 5.4% of boards against 97.9% now (see below).
`board_detect.py` keeps it as a fallback and as the baseline for the report.

**How moves are read without recognising pieces.** From a known position, every legal move predicts
a new occupancy grid, and the observed grid picks the move. Captures, castling, en passant and
promotion need no special cases. When two captures leave the same occupancy (Qd1xd7 vs Qd1xg4),
the tie goes to the destination square whose appearance changed most.

## Setup

```bash
cd CourseProject
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
brew install stockfish        # optional: without it the app tracks moves but shows no suggestion
```

## Run

```bash
.venv/bin/python app.py --source synthetic   # no camera needed: plays a scripted game
.venv/bin/python app.py                      # webcam; set up the starting position, press c
.venv/bin/python app.py --source game.mp4    # recorded video (demo backup)
.venv/bin/python -m pytest -q tests          # 7 tests: both detectors, orientation, move inference, tracking
```

Keys: `c` detect board · `m` manual 4-click corners · `o` rotate mapping 90° · `r` reset ·
`u` undo · `d` debug windows (edges, Hough lines, warped board, occupancy dots) · `s` screenshot ·
`space` pause · `q` quit.

Camera tips: mount it above and slightly to one side, so the board is fully visible and tall pieces
cover as little of the squares behind them as possible. Use even lighting.

## Status

Working, and checked on synthetic frames:
- board detection with orientation, both detectors: at least 16 of 20 synthetic views (5 perspectives × 4 rotations) within 5 px
- move inference, including capture, castling and en passant
- tracking a 9-move game from frames (including a capture and castling)
- overlay rendering

### Real photos: ChessReD2K

[ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f) has smartphone photos
taken after every move of 100 games (Masouris & van Gemert, 2023, CC BY-NC-SA 4.0). In 2,078 of
them, from 20 games, the board corners are labelled by hand. Download `annotations.json` and
`chessred2k.zip` into `datasets/chessred/` (git ignores it), unzip there, then run:

```bash
.venv/bin/python tools/eval_chessred.py                  # square-lattice detector, ~1.5 min on 2,078 images
.venv/bin/python tools/eval_chessred.py --method hough   # the first, Hough-based detector
.venv/bin/python tools/eval_chessred.py --split test --limit 200
```

It writes `output/eval_chessred/<method>/results.csv`, `summary.txt`, and drawings of failures
under `failures/` (green = label, red = detection). Corner error is measured in board squares, so
it doesn't depend on image size. "Correct" means every corner is within 0.25 squares. Images are
resized to 1024 px:

| Detector | images | board found | correct | median error (correct) | time (median) |
|---|---|---|---|---|---|
| Hough lines + lattice search (first version) | 2078 | 36.7% | 5.4% | 0.167 sq | 175 ms |
| **Dark-square lattice** | 2078 | 100% | **97.9%** | **0.060 sq** | 82 ms |
| ↳ Apple iPhone 12 | 741 | 100% | 97.6% | 0.061 sq | |
| ↳ Huawei P40 pro | 630 | 100% | 97.8% | 0.062 sq | |
| ↳ Samsung Galaxy S8 | 707 | 100% | 98.3% | 0.059 sq | |
| ↳ ChessReD2K test split only | 306 | 100% | 98.4% | 0.059 sq | |

On the 18 starting-position photos the detector got right, auto-orientation also put a8 in the
correct corner 18/18 times.

How the square detector got there, step by step. Each step was measured on the full benchmark,
which makes a good table for the report:

| Change | correct |
|---|---|
| Hough lines + lattice search | 5.4% |
| Dark squares + lattice growing, with guards against a collapsing homography | 18.5%* |
| Choose the 8×8 window among a larger lattice (stray blobs land on far lattice points) | 86.5%* |
| Score near-best windows too, not only the one with the most squares | 90.0%* |
| Refit using every square's corners before X-corner refinement | 95.9% |
| Threshold block larger than a square | 97.5% |
| Erosion at three strengths, plus nested contours (`RETR_CCOMP`) | 98.5% |
| Window chosen by dark/light alternation, so a dark wooden frame works too | 97.9% |

\* measured on an evenly spread 200-image sample while developing

The last step costs 0.6 points on ChessReD, where every board has a white margin, but makes the
detector work on boards with a dark frame (the synthetic tests). It is the more general choice.

Remaining failures are mostly a board shifted by one row: the 8×8 window is chosen one cell off
when many pieces stand on the edge rows.

Not yet tried on a live camera. Expect to tune these:
- `occupancy.py` crop margin and score weights. Real 3D pieces spill into the square behind them.
- `tracker.MotionGate` threshold and number of still frames

## Roadmap (submission deadline 9 Jan 2027)

1. Get it working with a real board and webcam: tune occupancy, record a demo video.
2. Evaluation for the report: board detection rate over N real frames and lighting conditions,
   move-tracking accuracy over full recorded games, FPS.
3. Piece recognition: collect data with `tools/collect_dataset.py`, train with `tools/train_hog_svm.py`,
   add template matching and a small CNN. Compare all three with confusion matrices. This lets the
   app start from any position (FEN from the image).
4. Optional: implement the Hough accumulator or the DLT homography yourself and compare against OpenCV.

## Documentation outline (required by the course)

Title page (names, faculty numbers, topic) · topic, goals and tasks · description: features, methods
and algorithms (the table above), tools and libraries (Python, OpenCV, NumPy, python-chess,
Stockfish) · implementation (module list above) · examples (screenshots via `s`, the debug views) ·
conclusions and future work · references.
