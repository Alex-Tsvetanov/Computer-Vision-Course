#!/usr/bin/env bash
# Build and run every Exercise 4 C++ task headless; results go to cpp/output/.
set -euo pipefail
cd "$(dirname "$0")"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build -j > /dev/null
for t in task1_1a_harris task1_1b_shi_tomasi task1_2a_feature_detection task1_2b_feature_description \
         task1_2c_flann_matching task1_2d_akaze_matching task1_2e_akaze_tracking task1_2f_feature_homography \
         task1_3_stitching; do
  echo "== $t"; "build/$t" --headless
done
build/task1_3_stitching --mode scans s1.jpg s2.jpg --output task1_3_s_scans.jpg --headless
echo "== task2_1_face_eye_detection"
build/task2_1_face_eye_detection --headless
build/task2_1_face_eye_detection solvay_conference_1927.jpg --headless
echo "== task2_2_face_anonymize"
for m in pixelate gaussian median pixelate_blur; do
  build/task2_2_face_anonymize --method "$m" --headless
done
build/task2_2_face_anonymize --method gaussian --shape ellipse --headless
build/task2_2_face_anonymize --method pixelate --blocks 4 --headless
build/task2_2_face_anonymize lena.jpg --method pixelate --blocks 12 --headless
