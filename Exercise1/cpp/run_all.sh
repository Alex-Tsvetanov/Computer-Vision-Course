#!/usr/bin/env bash
# Build and run every Exercise 1 C++ task headless; results go to cpp/output/.
set -euo pipefail
cd "$(dirname "$0")"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build -j > /dev/null
for t in task1_display_image task2_smoothing task3_sobel task4_laplace task5_canny task6_threshold; do
  echo "== $t"; "build/$t" --headless
done
echo "== task7_binary_pipeline"
build/task7_binary_pipeline --headless
build/task7_binary_pipeline ../data/stuff.jpg --filter median --operator laplace --threshold fixed --value 40 --headless
build/task7_binary_pipeline ../data/sudoku.png --filter bilateral --operator scharr --threshold adaptive --value 10 --headless
