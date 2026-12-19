"""Feature detectors used in task 1.2 (SURF from the tutorials is non-free, so SIFT/ORB/AKAZE stand in)."""
import cv2 as cv


def create(name):
    """Detector/descriptor by name and the matcher norm that fits its descriptors."""
    if name == "sift":
        return cv.SIFT_create(), cv.NORM_L2
    if name == "orb":
        return cv.ORB_create(nfeatures=1000), cv.NORM_HAMMING
    if name == "akaze":
        return cv.AKAZE_create(), cv.NORM_HAMMING
    raise SystemExit(f"unknown detector: {name} (sift, orb or akaze)")


NAMES = ["sift", "orb", "akaze"]
