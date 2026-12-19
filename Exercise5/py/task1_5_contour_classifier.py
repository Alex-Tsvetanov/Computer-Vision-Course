"""Task 1.5 (independent): classify objects by the parameters of their contours.

    training image -> threshold -> contours -> feature vectors (+ labels from the CSV) -> normalise -> SVM, KNN
    input image    -> threshold -> contours -> feature vectors -> normalise -> predict -> annotated image + CSV

The contour parameters are the ones of Exercise 2, task 4 (task4_object_properties.py):
    area, length (perimeter), aspect ratio, extent, solidity, equivalent diameter, orientation, mean intensity.

Three feature sets are compared:
    raw        the eight parameters exactly as above;
    upright    like invariant, but aspect ratio and extent from the upright cv.boundingRect (as in Exercise 2),
               which change when the object is rotated;
    invariant  (default) four scale-, rotation- and colour-independent shape descriptors built from them:
                 aspect ratio and extent measured in the rotated bounding rectangle (cv.minAreaRect),
                   so they do not change when the object turns,
                 solidity (area / convex hull area),
                 circularity = (pi * equivalent diameter / length)^2 = 4 pi area / length^2.
               Area, length and equivalent diameter alone only give the size, orientation is random and
               mean intensity is the colour, so none of them says anything about the shape.

Every feature is normalised to zero mean and unit variance (statistics of the training set). Two classifiers are
trained on data/shapes_train.png: an RBF SVM (C and gamma chosen by cv.ml.SVM.trainAuto, 10-fold cross-validation)
and k-nearest neighbours (k = 3). Images with a data/<name>_labels.csv file (class, cx, cy per object) are scored.

Examples:
    python task1_5_contour_classifier.py                                   # data/shapes_test.png, with accuracy
    python task1_5_contour_classifier.py ../data/detect_blob.png
    python task1_5_contour_classifier.py ../data/pic1.png --invert --thresh 0
"""
import math
import os

import numpy as np
import cv2 as cv

import cvutil

CLASSES = ["circle", "ellipse", "triangle", "square", "rectangle", "hexagon", "star"]
RAW = ["area", "length", "aspect_ratio", "extent", "solidity", "equivalent_diameter", "orientation", "mean_intensity"]
INVARIANT = ["rot_aspect_ratio", "rot_extent", "solidity", "circularity"]
UPRIGHT = ["aspect_ratio", "extent", "solidity", "circularity"]
FEATURE_SETS = {"raw": RAW, "upright": UPRIGHT, "invariant": INVARIANT}
K_NEIGHBOURS = 3


def object_properties(cnt, gray, binary):
    """Exercise 2 task 4 properties, plus length and the rotation-invariant variants."""
    m = cv.moments(cnt)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]

    area = cv.contourArea(cnt)
    length = cv.arcLength(cnt, True)
    x, y, w, h = cv.boundingRect(cnt)
    hull_area = cv.contourArea(cv.convexHull(cnt))
    orientation = cv.fitEllipse(cnt)[2] if len(cnt) >= 5 else 0.0
    (_, _), (rw, rh), _ = cv.minAreaRect(cnt)
    equivalent_diameter = math.sqrt(4 * area / math.pi)

    # The filled contour also covers holes (a ring, a frame); keep only the object's pixels
    mask = np.zeros(gray.shape, np.uint8)
    cv.drawContours(mask, [cnt], 0, 255, cv.FILLED)
    mask = cv.bitwise_and(mask, binary)
    mean_intensity = cv.mean(gray, mask=mask)[0]

    return {
        "cx": cx, "cy": cy,
        "area": area,
        "length": length,
        "aspect_ratio": w / h,
        "extent": area / (w * h),
        "solidity": area / hull_area,
        "equivalent_diameter": equivalent_diameter,
        "orientation": orientation,
        "mean_intensity": mean_intensity,
        "rot_aspect_ratio": min(rw, rh) / max(rw, rh),
        "rot_extent": area / (rw * rh),
        "circularity": (math.pi * equivalent_diameter / length) ** 2,
    }


def find_objects(img, thresh, invert, min_area):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    flags = cv.THRESH_BINARY_INV if invert else cv.THRESH_BINARY
    if thresh == 0:
        flags |= cv.THRESH_OTSU
    _, binary = cv.threshold(gray, thresh, 255, flags)
    contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv.contourArea(c) >= min_area]
    # number the objects top-to-bottom, then left-to-right
    contours.sort(key=lambda c: (cv.boundingRect(c)[1], cv.boundingRect(c)[0]))
    return contours, [object_properties(c, gray, binary) for c in contours]


def load_labels(image_path, contours):
    """Ground-truth class index per contour from <image>_labels.csv (the contour containing (cx, cy)), or None."""
    path = os.path.splitext(image_path if os.path.exists(image_path) else os.path.join(cvutil.DATA_DIR, image_path))[0]
    path += "_labels.csv"
    if not os.path.exists(path):
        return None
    truth = [-1] * len(contours)
    with open(path) as f:
        next(f)
        for line in f:
            cls, x, y = line.strip().split(",")
            for i, c in enumerate(contours):
                if cv.pointPolygonTest(c, (float(x), float(y)), False) >= 0:
                    truth[i] = CLASSES.index(cls)
                    break
            else:
                print(f"warning: no object at ({x}, {y}) ({cls})")
    return truth


def matrix(objects, names):
    return np.array([[o[n] for n in names] for o in objects], np.float64)


class Classifier:
    """Normalisation + SVM + KNN for one feature set."""

    def __init__(self, names, objects, labels):
        self.names = names
        X = matrix(objects, names)
        self.mean = X.mean(axis=0)  # float64
        self.std = X.std(axis=0)
        Xn = self.normalise(X)
        y = np.array(labels, np.int32).reshape(-1, 1)

        self.svm = cv.ml.SVM_create()
        self.svm.setType(cv.ml.SVM_C_SVC)
        self.svm.setKernel(cv.ml.SVM_RBF)
        self.svm.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER + cv.TERM_CRITERIA_EPS, 1000, 1e-6))
        cv.setRNGSeed(12345)  # trainAuto shuffles the folds with the global RNG
        self.svm.trainAuto(Xn, cv.ml.ROW_SAMPLE, y)

        self.knn = cv.ml.KNearest_create()
        self.knn.train(Xn, cv.ml.ROW_SAMPLE, y)

    def normalise(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)

    def predict(self, objects):
        Xn = self.normalise(matrix(objects, self.names))
        svm = self.svm.predict(Xn)[1].ravel().astype(int)
        knn = self.knn.findNearest(Xn, K_NEIGHBOURS)[1].ravel().astype(int)
        return svm, knn


def accuracy(pred, truth):
    pairs = [(p, t) for p, t in zip(pred, truth) if t >= 0]
    return sum(p == t for p, t in pairs) / len(pairs)


def print_confusion(pred, truth):
    n = len(CLASSES)
    cm = np.zeros((n, n), int)
    for p, t in zip(pred, truth):
        if t >= 0:
            cm[t, p] += 1
    short = [c[:4] for c in CLASSES]
    print("confusion matrix (rows = true class, columns = predicted):")
    print(f"{'':>10}" + "".join(f"{s:>6}" for s in short))
    for i, c in enumerate(CLASSES):
        print(f"{c:>10}" + "".join(f"{v:>6}" for v in cm[i]))


def main():
    p = cvutil.parser(__doc__, "shapes_test.png")
    p.add_argument("--train", default="shapes_train.png", help="labelled training image (default shapes_train.png)")
    p.add_argument("--thresh", type=int, default=10, help="binarization threshold, 0 = Otsu (default 10)")
    p.add_argument("--invert", action="store_true", help="objects are darker than the background")
    p.add_argument("--min-area", type=float, default=50, help="ignore smaller contours (default 50 px)")
    p.add_argument("--features", choices=FEATURE_SETS, default="invariant",
                   help="feature set used for the annotated image and the CSV (default invariant)")
    args = p.parse_args()

    # --- training: the generated image is always light objects on black, threshold 10
    train_img = cvutil.load(args.train)
    train_contours, train_objects = find_objects(train_img, 10, False, 50)
    train_labels = load_labels(args.train, train_contours)
    if train_labels is None or min(train_labels) < 0:
        raise SystemExit(f"{args.train}: every object needs a label in the _labels.csv file")
    counts = ", ".join(f"{train_labels.count(i)} {c}" for i, c in enumerate(CLASSES))
    print(f"training: {cvutil.stem(args.train)}, {len(train_objects)} objects ({counts})")
    classifiers = {name: Classifier(names, train_objects, train_labels) for name, names in FEATURE_SETS.items()}
    for name, clf in classifiers.items():
        print(f"  {name:<9} SVM C = {clf.svm.getC():g}, gamma = {clf.svm.getGamma():g}, "
              f"{clf.svm.getSupportVectors().shape[0]} support vectors; KNN k = {K_NEIGHBOURS}")

    # --- classification of the input image
    src = cvutil.load(args.image)
    name = cvutil.stem(args.image)
    contours, objects = find_objects(src, args.thresh, args.invert, args.min_area)
    truth = load_labels(args.image, contours)
    print(f"\n{name}: {len(objects)} objects" + ("" if truth is None else ", labelled"))

    predictions = {fs: clf.predict(objects) for fs, clf in classifiers.items()}
    if truth is not None:
        labelled = sum(t >= 0 for t in truth)
        print(f"accuracy on {labelled} labelled objects:")
        print(f"  {'features':<10} {'SVM':>7} {'KNN':>7}   (on the training image: SVM, KNN)")
        for fs, (svm, knn) in predictions.items():
            tr_svm, tr_knn = classifiers[fs].predict(train_objects)
            print(f"  {fs:<10} {accuracy(svm, truth) * 100:>6.1f}% {accuracy(knn, truth) * 100:>6.1f}%"
                  f"   ({accuracy(tr_svm, train_labels) * 100:.1f}%, {accuracy(tr_knn, train_labels) * 100:.1f}%)")
        print(f"{args.features} features, SVM:")
        print_confusion(predictions[args.features][0], truth)

    svm, knn = predictions[args.features]
    shown = INVARIANT if args.features == "invariant" else ["area", "length", "aspect_ratio", "solidity"]
    print(f"\n{'id':>3} {'cx':>6} {'cy':>6} " + " ".join(f"{n[:10]:>10}" for n in shown)
          + f" {'SVM':>10} {'KNN':>10} {'true':>10}")
    for i, o in enumerate(objects):
        t = "-" if truth is None or truth[i] < 0 else CLASSES[truth[i]]
        print(f"{i + 1:>3} {o['cx']:>6.1f} {o['cy']:>6.1f} " + " ".join(f"{o[n]:>10.3f}" for n in shown)
              + f" {CLASSES[svm[i]]:>10} {CLASSES[knn[i]]:>10} {t:>10}")

    fields = ["id", "cx", "cy"] + RAW + ["rot_aspect_ratio", "rot_extent", "circularity"]
    with open(cvutil.save_path(f"task1_5_{name}_objects.csv"), "w") as f:
        f.write(",".join(fields + ["svm", "knn", "true"]) + "\n")
        for i, o in enumerate(objects):
            t = "" if truth is None or truth[i] < 0 else CLASSES[truth[i]]
            f.write(",".join([str(i + 1)] + [f"{o[k]:.4f}" for k in fields[1:]]
                             + [CLASSES[svm[i]], CLASSES[knn[i]], t]) + "\n")
    print(f"saved output/task1_5_{name}_objects.csv")

    # --- annotated image: contour + SVM class; green = correct, red = wrong, yellow = no ground truth
    annotated = src.copy()
    n_wrong = 0
    for i, (c, o) in enumerate(zip(contours, objects)):
        if truth is None or truth[i] < 0:
            colour = (0, 255, 255)
        elif truth[i] == svm[i]:
            colour = (0, 255, 0)
        else:
            colour = (0, 0, 255)
            n_wrong += 1
        cv.drawContours(annotated, [c], 0, colour, 2)
        label = CLASSES[svm[i]] if knn[i] == svm[i] else f"{CLASSES[svm[i]]}/{CLASSES[knn[i]]}"
        if truth is not None and truth[i] >= 0 and truth[i] != svm[i]:
            label += f" ({CLASSES[truth[i]]})"
        (tw, th), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        org = (int(round(o["cx"] - tw / 2)), int(round(o["cy"] + th / 2)))
        cv.putText(annotated, label, org, cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(annotated, label, org, cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv.LINE_AA)
    summary = f"{len(objects)} objects, {args.features} features, SVM"
    if truth is not None:
        summary += f": {len(objects) - n_wrong} correct, {n_wrong} wrong"
    cv.putText(annotated, summary, (10, annotated.shape[0] - 10), cv.FONT_HERSHEY_SIMPLEX, 0.6,
               (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(annotated, summary, (10, annotated.shape[0] - 10), cv.FONT_HERSHEY_SIMPLEX, 0.6,
               (255, 255, 255), 1, cv.LINE_AA)
    cvutil.show("Classified objects", annotated, f"task1_5_{name}_classified.png", args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
