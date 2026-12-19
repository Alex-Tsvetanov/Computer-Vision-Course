"""Task 1.1: support vector machine on linearly separable data.

Python port of https://docs.opencv.org/4.8.0/d1/d73/tutorial_introduction_to_svm.html
Four 2-D training points with labels 1 / -1, a linear C-SVC, and the decision regions over a 512x512 image:
green = class 1, blue = class -1; training points black (1) / white (-1); support vectors gray rings.
"""
import numpy as np
import cv2 as cv

import cvutil


def main():
    args = cvutil.parser(__doc__, None).parse_args()

    # Set up training data
    labels = np.array([1, -1, -1, -1], np.int32)
    trainingData = np.array([[501, 10], [255, 10], [501, 255], [10, 501]], np.float32)

    # Train the SVM
    svm = cv.ml.SVM_create()
    svm.setType(cv.ml.SVM_C_SVC)
    svm.setKernel(cv.ml.SVM_LINEAR)
    svm.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    svm.train(trainingData, cv.ml.ROW_SAMPLE, labels)

    # Data for visual representation
    width, height = 512, 512
    image = np.zeros((height, width, 3), np.uint8)

    # Show the decision regions given by the SVM
    # (the tutorial calls predict() per pixel; one call with all pixels gives the same result, faster)
    ys, xs = np.mgrid[0:height, 0:width]
    samples = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32)
    response = svm.predict(samples)[1].reshape(height, width)
    image[response == 1] = (0, 255, 0)
    image[response == -1] = (255, 0, 0)

    # Show the training data
    thickness = -1
    cv.circle(image, (501, 10), 5, (0, 0, 0), thickness)
    cv.circle(image, (255, 10), 5, (255, 255, 255), thickness)
    cv.circle(image, (501, 255), 5, (255, 255, 255), thickness)
    cv.circle(image, (10, 501), 5, (255, 255, 255), thickness)

    # Show support vectors
    thickness = 2
    sv = svm.getUncompressedSupportVectors()
    for i in range(sv.shape[0]):
        cv.circle(image, (int(sv[i, 0]), int(sv[i, 1])), 6, (128, 128, 128), thickness)
    print(f"{sv.shape[0]} support vectors: " + ", ".join(f"({x:.0f}, {y:.0f})" for x, y in sv))
    print(f"class 1 region: {np.mean(response == 1) * 100:.1f}% of the image")

    cvutil.show("SVM Simple Example", image, "task1_1_svm_linear.png", args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
