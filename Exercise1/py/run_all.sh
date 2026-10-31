#!/usr/bin/env bash
# Run every Exercise 1 task headless; results go to output/.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
for t in task1_display_image task2_smoothing task3_sobel task4_laplace task5_canny task6_threshold; do
  echo "== $t"; $PY "$t.py" --headless
done
echo "== task7_binary_pipeline"
$PY task7_binary_pipeline.py --headless
$PY task7_binary_pipeline.py ../data/stuff.jpg --filter median --operator laplace --threshold fixed --value 40 --headless
$PY task7_binary_pipeline.py ../data/sudoku.png --filter bilateral --operator scharr --threshold adaptive --value 10 --headless
