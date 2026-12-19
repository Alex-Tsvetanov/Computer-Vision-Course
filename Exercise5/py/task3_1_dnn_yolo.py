"""Task 3.1b: object detection with YOLO in the OpenCV dnn module.

Following https://docs.opencv.org/4.8.0/da/d9d/tutorial_dnn_yolo.html and samples/dnn/object_detection.py:
    image -> cv.dnn.blobFromImage (416x416, scale 1/255, RGB) -> YOLOv4-tiny (Darknet, 80 COCO classes)
          -> boxes with confidence >= --conf -> non-maximum suppression (cv.dnn.NMSBoxes, --nms) -> boxes + labels
Model files (models/, gitignored): run py/download_models.sh first.
"""
import numpy as np
import cv2 as cv

import cvutil


def main():
    p = cvutil.parser(__doc__, "messi5.jpg")
    p.add_argument("--conf", type=float, default=0.5, help="confidence threshold (default 0.5)")
    p.add_argument("--nms", type=float, default=0.4, help="non-maximum suppression threshold (default 0.4)")
    args = p.parse_args()

    with open(cvutil.model_path("object_detection_classes_yolov4.txt")) as f:
        classes = [line.strip() for line in f]

    net = cv.dnn.readNetFromDarknet(cvutil.model_path("yolov4-tiny.cfg"), cvutil.model_path("yolov4-tiny.weights"))
    net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    outNames = net.getUnconnectedOutLayersNames()

    frame = cvutil.load(args.image)
    name = cvutil.stem(args.image)
    frameHeight, frameWidth = frame.shape[:2]

    # Create a 4D blob from a frame and run the model
    blob = cv.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(outNames)

    # Each output row: center x, center y, width, height (relative), objectness, 80 class scores
    classIds, confidences, boxes = [], [], []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            classId = int(np.argmax(scores))
            confidence = float(scores[classId])
            if confidence >= args.conf:
                center_x = int(detection[0] * frameWidth)
                center_y = int(detection[1] * frameHeight)
                width = int(detection[2] * frameWidth)
                height = int(detection[3] * frameHeight)
                left = int(center_x - width / 2)
                top = int(center_y - height / 2)
                classIds.append(classId)
                confidences.append(confidence)
                boxes.append([left, top, width, height])

    indices = cv.dnn.NMSBoxes(boxes, confidences, args.conf, args.nms)
    indices = sorted(np.array(indices).flatten().tolist(), key=lambda i: -confidences[i])

    t, _ = net.getPerfProfile()
    ms = t * 1000.0 / cv.getTickFrequency()
    print(f"{name}: inference {ms:.1f} ms, {len(boxes)} candidate boxes, {len(indices)} after NMS")
    out = frame.copy()
    for i in indices:
        left, top, width, height = boxes[i]
        label = f"{classes[classIds[i]]}: {confidences[i]:.2f}"
        print(f"  {label:<22} box x={left} y={top} w={width} h={height}")
        cv.rectangle(out, (left, top), (left + width, top + height), (0, 255, 0), 2)
        (lw, lh), baseLine = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(top, lh)
        cv.rectangle(out, (left, top - lh), (left + lw, top + baseLine), (255, 255, 255), cv.FILLED)
        cv.putText(out, label, (left, top), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)
    cv.putText(out, f"Inference time: {ms:.0f} ms", (10, frameHeight - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5,
               (0, 0, 255), 1, cv.LINE_AA)

    cvutil.show("YOLO object detection", out, f"task3_1_yolo_{name}.png", args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
