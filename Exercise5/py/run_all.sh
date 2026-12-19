#!/usr/bin/env bash
# Run every Exercise 5 task headless; results go to output/.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
./download_models.sh > /dev/null
for t in task1_1_svm_linear task1_2_svm_nonlinear task1_3_pca task1_4_kmeans_points task1_4_kmeans_quantization; do
  echo "== $t"; $PY "$t.py" --headless
done
echo "== task1_5_contour_classifier"
$PY task1_5_contour_classifier.py --headless
$PY task1_5_contour_classifier.py ../data/shapes_test_hard.jpg --thresh 40 --headless
$PY task1_5_contour_classifier.py ../data/shapes_train.png --headless
$PY task1_5_contour_classifier.py ../data/detect_blob.png --headless
$PY task1_5_contour_classifier.py ../data/pic1.png --invert --thresh 0 --headless
echo "== task2_stereo_depth"
$PY task2_stereo_depth.py --headless
echo "== task3_1_dnn_classification"
$PY task3_1_dnn_classification.py --headless
$PY task3_1_dnn_classification.py ../data/fruits.jpg --headless
echo "== task3_1_dnn_yolo"
$PY task3_1_dnn_yolo.py --headless
$PY task3_1_dnn_yolo.py ../data/fruits.jpg --headless
