#!/usr/bin/env bash
# Build and run every Exercise 5 C++ task headless; results go to cpp/output/.
set -euo pipefail
cd "$(dirname "$0")"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build -j > /dev/null
../py/download_models.sh > /dev/null
for t in task1_1_svm_linear task1_2_svm_nonlinear task1_3_pca task1_4_kmeans_points task1_4_kmeans_quantization; do
  echo "== $t"; "build/$t" --headless
done
echo "== task1_5_contour_classifier"
build/task1_5_contour_classifier --headless
build/task1_5_contour_classifier ../data/shapes_test_hard.jpg --thresh 40 --headless
build/task1_5_contour_classifier ../data/shapes_train.png --headless
build/task1_5_contour_classifier ../data/detect_blob.png --headless
build/task1_5_contour_classifier ../data/pic1.png --invert --thresh 0 --headless
echo "== task2_stereo_depth"
build/task2_stereo_depth --headless
echo "== task3_1_dnn_classification"
build/task3_1_dnn_classification --headless
build/task3_1_dnn_classification ../data/fruits.jpg --headless
echo "== task3_1_dnn_yolo"
build/task3_1_dnn_yolo --headless
build/task3_1_dnn_yolo ../data/fruits.jpg --headless
