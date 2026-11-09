# Course project: AR chess analyzer

A webcam watches a real chessboard. The app finds the board, follows the game move by move, and
draws the engine's best move as an arrow on the live video, lined up with the real board.

```
CourseProject/
├── app.py               live app (webcam, video file, or --source synthetic)
├── archess/
│   ├── board_detect.py  Canny → Hough → line families → lattice search → homography
│   ├── orientation.py   which corner is a8 (occupancy pattern, piece brightness, square parity)
│   ├── geometry.py      board coordinates, warping, square crops
│   ├── occupancy.py     empty / occupied per square (morphological gradient + std, calibrated)
│   ├── moves.py         occupancy change → legal move (python-chess), tie-break by appearance change
│   ├── tracker.py       motion gate (frame differencing) + game state
│   ├── engine.py        Stockfish in a background thread
│   ├── overlay.py       grid, highlights, arrow through the inverse homography
│   ├── pieces.py        piece recognition: HOG + SVM (CNN: TODO)
│   └── synthetic.py     generated frames with ground truth, for tests and camera-free demos
├── tools/               make_synthetic.py, collect_dataset.py, train_hog_svm.py
└── tests/               end-to-end tests on synthetic frames
```

## Which lectures each stage uses

| Stage | Methods | Lecture |
|---|---|---|
| Preprocessing | CLAHE, Gaussian blur | 2 |
| Board edges | Canny | 3 |
| Changed squares, hand in view | frame differencing, region change | 4 |
| Occupancy features | morphological gradient | 5 |
| Grid lines | standard Hough transform, k-means on (cos 2θ, sin 2θ) | 6 |
| Empty vs occupied | texture (grey-level std, gradient energy) | 7 |
| Top-down view, AR overlay | homography, perspective warp and its inverse | 8 |
| Piece recognition | template matching (planned) | 9 |
| Piece recognition | HOG + SVM | 10 |
| Piece recognition | small CNN via `cv.dnn` (planned) | 11 |

**How the board is found.** Hough returns many lines, including false ones from piece rows and the
board's frame. The lines are split into two direction families. The search then tries every pair
of lines from one family against every pair from the other as the board border, mapping each
quad to an 8×8 square. A quad scores by how many of all line intersections land on integer
lattice points. Only the real border puts the 9×9 grid on integers. The search is vectorised
(batched DLT) and takes about 30 ms. The homography is then refined with all lattice inliers.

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
.venv/bin/python -m pytest -q tests          # 6 tests: detection, orientation, move inference, tracking
```

Keys: `c` detect board · `m` manual 4-click corners · `o` rotate mapping 90° · `r` reset ·
`u` undo · `d` debug windows (edges, Hough lines, warped board, occupancy dots) · `s` screenshot ·
`space` pause · `q` quit.

Camera tips: mount it above and slightly to one side, so the board is fully visible and tall pieces
cover as little of the squares behind them as possible. Use even lighting.

## Status

Working, and checked on synthetic frames:
- board detection with orientation: 18 of 20 synthetic views (5 perspectives × 4 rotations) within 5 px
- move inference, including capture, castling and en passant
- tracking a 9-move game from frames (including a capture and castling)
- overlay rendering

Not yet tried on a real camera. Expect to tune these:
- `occupancy.py` crop margin and score weights. Real 3D pieces spill into the square behind them.
- `tracker.MotionGate` threshold and number of still frames
- the Canny thresholds in `board_detect.auto_canny`

Failure mode seen so far: when the Hough step misses one of the outer board lines, the lattice
search locks onto a grid one row smaller. The `m` key is the manual fallback. A real fix is to
extend the lattice by ±1 line and keep whichever version has strong edges along all four sides.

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
