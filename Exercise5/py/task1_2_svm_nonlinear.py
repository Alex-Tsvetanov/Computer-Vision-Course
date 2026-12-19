"""Task 1.2: support vector machines for non-linearly separable data, with five kernels.

Python port of https://docs.opencv.org/4.8.0/d0/dcc/tutorial_non_linear_svms.html
Two classes of 100 random points each; 90% of each class is linearly separable (x < 0.4*W or x > 0.6*W),
the other 10% are mixed in the middle strip. One C-SVC is trained per kernel (LINEAR, RBF, SIGMOID, CHI2, INTER)
and its decision regions are drawn: dark green = class 1, dark blue = class 2, support vectors = gray rings.

Differences from the tutorial (so that the kernels can be compared):
  * the random data comes from cv.randu with cv.setRNGSeed(100), so Python and C++ get the same points;
  * the coordinates are divided by 512 before training (features in [0, 1]); RBF/SIGMOID/CHI2 depend on the
    scale of the data, and CHI2 needs non-negative features;
  * C = 10 for every kernel (the tutorial uses C = 0.1 with LINEAR only); gamma/coef0 per kernel below.
"""
import numpy as np
import cv2 as cv

import cvutil

NTRAINING_SAMPLES = 100  # Number of training samples per class
FRAC_LINEAR_SEP = 0.9    # Fraction of samples which compose the linear separable part
WIDTH, HEIGHT = 512, 512

# name, kernel, gamma, coef0
KERNELS = [
    ("LINEAR", cv.ml.SVM_LINEAR, 1, 0),
    ("RBF", cv.ml.SVM_RBF, 10, 0),
    ("SIGMOID", cv.ml.SVM_SIGMOID, 1, -1),
    ("CHI2", cv.ml.SVM_CHI2, 10, 0),
    ("INTER", cv.ml.SVM_INTER, 1, 0),
]


def make_data():
    trainData = np.zeros((2 * NTRAINING_SAMPLES, 2), np.float32)
    labels = np.zeros((2 * NTRAINING_SAMPLES, 1), np.int32)
    cv.setRNGSeed(100)  # Random value generation class

    def fill(rows, col, low, high):
        c = np.zeros((rows.stop - rows.start, 1), np.float32)
        cv.randu(c, low, high)
        trainData[rows, col:col + 1] = c

    # Set up the linearly separable part of the training data
    nLinearSamples = int(FRAC_LINEAR_SEP * NTRAINING_SAMPLES)
    # Generate random points for the class 1: x in [0, 0.4), y in [0, 1)
    fill(slice(0, nLinearSamples), 0, 0.0, 0.4 * WIDTH)
    fill(slice(0, nLinearSamples), 1, 0.0, HEIGHT)
    # Generate random points for the class 2: x in [0.6, 1), y in [0, 1)
    fill(slice(2 * NTRAINING_SAMPLES - nLinearSamples, 2 * NTRAINING_SAMPLES), 0, 0.6 * WIDTH, WIDTH)
    fill(slice(2 * NTRAINING_SAMPLES - nLinearSamples, 2 * NTRAINING_SAMPLES), 1, 0.0, HEIGHT)
    # Set up the non-linearly separable part: x in [0.4, 0.6), y in [0, 1)
    fill(slice(nLinearSamples, 2 * NTRAINING_SAMPLES - nLinearSamples), 0, 0.4 * WIDTH, 0.6 * WIDTH)
    fill(slice(nLinearSamples, 2 * NTRAINING_SAMPLES - nLinearSamples), 1, 0.0, HEIGHT)

    # Set up the labels for the classes
    labels[0:NTRAINING_SAMPLES] = 1   # Class 1
    labels[NTRAINING_SAMPLES:] = 2    # Class 2
    return trainData, labels


def main():
    p = cvutil.parser(__doc__, None)
    p.add_argument("--C", type=float, default=10, help="SVM parameter C for every kernel (default 10)")
    args = p.parse_args()

    trainData, labels = make_data()
    X = trainData / np.float32(WIDTH)

    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = (np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32) / np.float32(WIDTH))

    print(f"{'kernel':<8} {'C':>5} {'gamma':>5} {'coef0':>5} {'SVs':>4} {'train acc.':>10}")
    for name, kernel, gamma, coef0 in KERNELS:
        # Train the SVM
        svm = cv.ml.SVM_create()
        svm.setType(cv.ml.SVM_C_SVC)
        svm.setKernel(kernel)
        svm.setC(args.C)
        svm.setGamma(gamma)
        svm.setCoef0(coef0)
        svm.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER, int(1e7), 1e-6))
        svm.train(X, cv.ml.ROW_SAMPLE, labels)

        accuracy = np.mean(svm.predict(X)[1].ravel() == labels.ravel())

        # Show the decision regions
        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        response = svm.predict(grid)[1].reshape(HEIGHT, WIDTH)
        image[response == 1] = (0, 100, 0)
        image[response == 2] = (100, 0, 0)

        # Show the training data
        for (x, y), label in zip(trainData, labels.ravel()):
            color = (0, 255, 0) if label == 1 else (255, 0, 0)
            cv.circle(image, (int(x), int(y)), 3, color, -1)

        # Show support vectors (LINEAR keeps a single compressed vector, so ask for the uncompressed ones)
        sv = svm.getUncompressedSupportVectors() if kernel == cv.ml.SVM_LINEAR else svm.getSupportVectors()
        for x, y in sv * WIDTH:
            cv.circle(image, (int(x), int(y)), 6, (128, 128, 128), 2)

        cv.putText(image, f"{name}  train acc. {accuracy * 100:.1f}%  SVs {len(sv)}", (10, 25),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv.LINE_AA)
        print(f"{name:<8} {args.C:>5g} {gamma:>5g} {coef0:>5g} {len(sv):>4} {accuracy * 100:>9.1f}%")
        cvutil.show(f"SVM for Non-Linear Training Data ({name})", image,
                    f"task1_2_svm_{name.lower()}.png", args.headless)

    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
