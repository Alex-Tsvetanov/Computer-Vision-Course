#!/usr/bin/env bash
# Download the DNN models for task 3.1 into ../models/ (gitignored). Used by both the Python and C++ versions.
# The URLs and SHA-1 sums are the ones in opencv/samples/dnn/models.yml (tag 4.8.0).
set -euo pipefail
cd "$(dirname "$0")/../models"

fetch() {  # fetch <file> <url> [sha1]
  local file=$1 url=$2 sha=${3:-}
  if [ ! -s "$file" ]; then
    echo "downloading $file"
    curl -fsSL --retry 3 -o "$file.part" "$url"
    mv "$file.part" "$file"
  fi
  if [ -n "$sha" ]; then
    echo "$sha  $file" | shasum -a 1 -c - > /dev/null || { echo "SHA-1 mismatch: $file"; exit 1; }
  fi
  echo "ok $file"
}

# GoogLeNet (BVLC, Caffe) - tutorial dnn_googlenet
fetch bvlc_googlenet.caffemodel http://dl.caffe.berkeleyvision.org/bvlc_googlenet.caffemodel \
      405fc5acd08a3bb12de8ee5e23a96bec22f08204
fetch bvlc_googlenet.prototxt https://raw.githubusercontent.com/opencv/opencv_extra/4.8.0/testdata/dnn/bvlc_googlenet.prototxt
fetch classification_classes_ILSVRC2012.txt \
      https://raw.githubusercontent.com/opencv/opencv/4.8.0/samples/data/dnn/classification_classes_ILSVRC2012.txt

# YOLOv4-tiny (Darknet, COCO) - tutorial dnn_yolo
fetch yolov4-tiny.weights https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights \
      451caaab22fb9831aa1a5ee9b5ba74a35ffa5dcb
fetch yolov4-tiny.cfg https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg
fetch object_detection_classes_yolov4.txt \
      https://raw.githubusercontent.com/opencv/opencv/4.8.0/samples/data/dnn/object_detection_classes_yolov4.txt
