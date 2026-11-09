#!/usr/bin/env bash
# Run every Exercise 2 task headless; results go to output/.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
for t in task1_1_erosion_dilation task1_2_opening_closing task1_3_hit_or_miss task1_4_morph_lines \
         task2_1_find_contours task2_2_bounding_rects_circles task2_3_rotated_rects_ellipses task2_4_moments \
         task3_1_hough_lines task3_2_hough_circles; do
  echo "== $t"; $PY "$t.py" --headless
done
echo "== task4_object_properties"
$PY task4_object_properties.py --headless
$PY task4_object_properties.py ../data/pic1.png --invert --thresh 0 --headless
