#!/usr/bin/env bash
# Build and run every Exercise 3 C++ task headless; results go to cpp/output/.
set -euo pipefail
cd "$(dirname "$0")"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build -j > /dev/null
echo "== task1_1_watershed"
build/task1_1_watershed --headless
build/task1_1_watershed --method markers --headless
echo "== task1_2_inrange"
build/task1_2_inrange --headless
echo "== task1_3_blob_detection"
build/task1_3_blob_detection --headless
build/task1_3_blob_detection detect_blob.png --headless
echo "== task1_4_connected_components"
build/task1_4_connected_components --headless
build/task1_4_connected_components blobs.png --min-w 60 --max-h 30 --headless
echo "== task2_1_template_matching"
build/task2_1_template_matching --headless
build/task2_1_template_matching lena_tmpl.jpg --templ tmpl.png --mask mask.png --headless
echo "== task2_2_shape_matching"
build/task2_2_shape_matching --headless
build/task2_2_shape_matching --all --headless
echo "== task2_3_histogram_comparison"
build/task2_3_histogram_comparison --headless
echo "== task3_find_template"
build/task3_find_template --zoom 2 --headless
build/task3_find_template map.png --templ pin.png --thresh 0.8 --min-scale 0.6 --max-scale 1.4 \
    --shape-thresh 0.025 --min-area 100 --headless
