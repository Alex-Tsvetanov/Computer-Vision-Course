#!/usr/bin/env bash
# Run every Exercise 3 task headless; results go to output/.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
echo "== task1_1_watershed"
$PY task1_1_watershed.py --headless
$PY task1_1_watershed.py --method markers --headless
echo "== task1_2_inrange"
$PY task1_2_inrange.py --headless
echo "== task1_3_blob_detection"
$PY task1_3_blob_detection.py --headless
$PY task1_3_blob_detection.py detect_blob.png --headless
echo "== task1_4_connected_components"
$PY task1_4_connected_components.py --headless
$PY task1_4_connected_components.py blobs.png --min-w 60 --max-h 30 --headless
echo "== task2_1_template_matching"
$PY task2_1_template_matching.py --headless
$PY task2_1_template_matching.py lena_tmpl.jpg --templ tmpl.png --mask mask.png --headless
echo "== task2_2_shape_matching"
$PY task2_2_shape_matching.py --headless
$PY task2_2_shape_matching.py --all --headless
echo "== task2_3_histogram_comparison"
$PY task2_3_histogram_comparison.py --headless
echo "== task3_find_template"
$PY task3_find_template.py --zoom 2 --headless
$PY task3_find_template.py map.png --templ pin.png --thresh 0.8 --min-scale 0.6 --max-scale 1.4 \
    --shape-thresh 0.025 --min-area 100 --headless
