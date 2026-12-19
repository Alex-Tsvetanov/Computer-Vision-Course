#!/usr/bin/env bash
# Run every Exercise 4 task headless; results go to output/.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
for t in task1_1a_harris task1_1b_shi_tomasi task1_2a_feature_detection task1_2b_feature_description \
         task1_2c_flann_matching task1_2d_akaze_matching task1_2e_akaze_tracking task1_2f_feature_homography \
         task1_3_stitching; do
  echo "== $t"; $PY "$t.py" --headless
done
$PY task1_3_stitching.py --mode scans s1.jpg s2.jpg --output task1_3_s_scans.jpg --headless
echo "== task2_1_face_eye_detection"
$PY task2_1_face_eye_detection.py --headless
$PY task2_1_face_eye_detection.py solvay_conference_1927.jpg --headless
echo "== task2_2_face_anonymize"
for m in pixelate gaussian median pixelate_blur; do
  $PY task2_2_face_anonymize.py --method "$m" --headless
done
$PY task2_2_face_anonymize.py --method gaussian --shape ellipse --headless
$PY task2_2_face_anonymize.py --method pixelate --blocks 4 --headless
$PY task2_2_face_anonymize.py lena.jpg --method pixelate --blocks 12 --headless
