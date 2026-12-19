"""Task 1.3: principal component analysis (PCA) to find the orientation of objects.

Python port of https://docs.opencv.org/4.8.0/d1/dee/tutorial_introduction_to_pca.html
Every contour between 100 and 100000 px^2 is treated as a 2-D point set; its mean is the object's center,
the first eigenvector (green, length ~ eigenvalue) its main direction and the second one (cyan) the
perpendicular direction. The label shows the rotation angle the same way as the Python tutorial.
"""
from math import atan2, cos, sin, sqrt, pi

import numpy as np
import cv2 as cv

import cvutil


def drawAxis(img, p_, q_, colour, scale):
    p = list(p_)
    q = list(q_)
    angle = atan2(p[1] - q[1], p[0] - q[0])  # angle in radians
    hypotenuse = sqrt((p[1] - q[1]) * (p[1] - q[1]) + (p[0] - q[0]) * (p[0] - q[0]))

    # Here we lengthen the arrow by a factor of scale
    q[0] = p[0] - scale * hypotenuse * cos(angle)
    q[1] = p[1] - scale * hypotenuse * sin(angle)
    cv.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, 1, cv.LINE_AA)

    # create the arrow hooks
    p[0] = q[0] + 9 * cos(angle + pi / 4)
    p[1] = q[1] + 9 * sin(angle + pi / 4)
    cv.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, 1, cv.LINE_AA)

    p[0] = q[0] + 9 * cos(angle - pi / 4)
    p[1] = q[1] + 9 * sin(angle - pi / 4)
    cv.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, 1, cv.LINE_AA)


def getOrientation(pts, img):
    # Construct a buffer used by the pca analysis
    data_pts = pts.reshape(-1, 2).astype(np.float64)

    # Perform PCA analysis
    mean = np.empty((0))
    mean, eigenvectors, eigenvalues = cv.PCACompute2(data_pts, mean)

    # Store the center of the object
    cntr = (int(mean[0, 0]), int(mean[0, 1]))

    # Draw the principal components
    cv.circle(img, cntr, 3, (255, 0, 255), 2)
    p1 = (cntr[0] + 0.02 * eigenvectors[0, 0] * eigenvalues[0, 0],
          cntr[1] + 0.02 * eigenvectors[0, 1] * eigenvalues[0, 0])
    p2 = (cntr[0] - 0.02 * eigenvectors[1, 0] * eigenvalues[1, 0],
          cntr[1] - 0.02 * eigenvectors[1, 1] * eigenvalues[1, 0])
    drawAxis(img, cntr, p1, (0, 255, 0), 1)
    drawAxis(img, cntr, p2, (255, 255, 0), 5)

    angle = atan2(eigenvectors[0, 1], eigenvectors[0, 0])  # orientation in radians

    # Label with the rotation angle
    label = "  Rotation Angle: " + str(-int(np.rad2deg(angle)) - 90) + " degrees"
    cv.rectangle(img, (cntr[0], cntr[1] - 25), (cntr[0] + 250, cntr[1] + 10), (255, 255, 255), -1)
    cv.putText(img, label, (cntr[0], cntr[1]), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)

    return cntr, angle, eigenvalues[:, 0]


def main():
    args = cvutil.parser(__doc__, "pca_test1.jpg").parse_args()

    # Load image
    src = cvutil.load(args.image)
    cvutil.show("src", src, "task1_3_src.png", args.headless)

    # Convert image to grayscale
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)

    # Convert image to binary
    _, bw = cv.threshold(gray, 50, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    cvutil.save("task1_3_binary.png", bw)

    # Find all the contours in the thresholded image
    contours, _ = cv.findContours(bw, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)

    print(f"{'contour':>7} {'cx':>5} {'cy':>5} {'angle':>7} {'label':>6} {'lambda1':>9} {'lambda2':>9}")
    n = 0
    for i, c in enumerate(contours):
        # Calculate the area of each contour
        area = cv.contourArea(c)
        # Ignore contours that are too small or too large
        if area < 1e2 or 1e5 < area:
            continue

        # Draw each contour only for visualisation purposes
        cv.drawContours(src, contours, i, (0, 0, 255), 2)
        # Find the orientation of each shape
        cntr, angle, ev = getOrientation(c, src)
        n += 1
        print(f"{i:>7} {cntr[0]:>5} {cntr[1]:>5} {np.rad2deg(angle):>7.1f} {-int(np.rad2deg(angle)) - 90:>6} "
              f"{ev[0]:>9.1f} {ev[1]:>9.1f}")
    print(f"{n} objects")

    cvutil.show("output", src, "task1_3_pca.png", args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
