"""Task 3.1a: image classification with a pre-trained network (GoogLeNet, Caffe) in the OpenCV dnn module.

Python port of https://docs.opencv.org/4.8.0/d5/de7/tutorial_dnn_googlenet.html
    image -> cv.dnn.blobFromImage (224x224, mean (104, 117, 123), BGR) -> GoogLeNet -> 1000 ImageNet class scores
The five most probable classes are printed and written on the image.
Model files (models/, gitignored): run py/download_models.sh first.
"""
import numpy as np
import cv2 as cv

import cvutil


def main():
    p = cvutil.parser(__doc__, "squirrel_cls.jpg")
    p.add_argument("--top", type=int, default=5, help="number of classes to show (default 5)")
    args = p.parse_args()

    # Read the ImageNet class names (one per line; keep the first synonym)
    with open(cvutil.model_path("classification_classes_ILSVRC2012.txt")) as f:
        classes = [line.strip().split(",")[0] for line in f]

    # Read network
    net = cv.dnn.readNetFromCaffe(cvutil.model_path("bvlc_googlenet.prototxt"),
                                  cvutil.model_path("bvlc_googlenet.caffemodel"))
    net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)

    frame = cvutil.load(args.image)
    name = cvutil.stem(args.image)

    # Create a 4D blob from a frame and run the model
    blob = cv.dnn.blobFromImage(frame, 1.0, (224, 224), (104, 117, 123), swapRB=False, crop=False)
    net.setInput(blob)
    prob = net.forward().flatten()

    # Get the classes with the highest scores
    order = np.argsort(-prob)[:args.top]
    t, _ = net.getPerfProfile()
    ms = t * 1000.0 / cv.getTickFrequency()
    print(f"{name}: inference {ms:.1f} ms")
    for rank, i in enumerate(order, 1):
        print(f"  {rank}. {classes[i]:<25} (class {i:>3})  {prob[i] * 100:5.1f}%")

    # Put efficiency information and the top classes on the image
    out = frame.copy()
    lines = [f"Inference time: {ms:.0f} ms"] + [f"{classes[i]}: {prob[i] * 100:.1f}%" for i in order]
    for k, text in enumerate(lines):
        org = (10, 25 + 25 * k)
        cv.putText(out, text, org, cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(out, text, org, cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if k == 1 else (255, 255, 255), 1,
                   cv.LINE_AA)
    cvutil.show("Deep learning image classification in OpenCV", out, f"task3_1_classification_{name}.png",
                args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
