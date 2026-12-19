"""Task 1.3: high level stitching API (Stitcher class).

Python port of https://docs.opencv.org/4.8.0/d8/d19/tutorial_stitcher.html
Stitcher.create(mode) and stitch(images); PANORAMA mode (spherical warp, for photos turned around the
camera centre) or SCANS mode (affine, for flat scenes such as scanned documents).

Examples:
    python task1_3_stitching.py                         # every test set from data/: a1-a3, s1-s2, boat1-3
    python task1_3_stitching.py a1.png a2.png a3.png    # one panorama from these images
    python task1_3_stitching.py --mode scans s1.jpg s2.jpg --output my_pano.jpg
"""
import argparse
import time

import cv2 as cv

import cvutil

# opencv_extra/testdata/stitching (the boat photos are downscaled from 3888x2592 to 972x648)
TEST_SETS = {
    "a": ["a1.png", "a2.png", "a3.png"],
    "s": ["s1.jpg", "s2.jpg"],
    "boat": ["boat1.jpg", "boat2.jpg", "boat3.jpg"],
}
STATUS = {cv.Stitcher_OK: "OK", cv.Stitcher_ERR_NEED_MORE_IMGS: "ERR_NEED_MORE_IMGS",
          cv.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "ERR_HOMOGRAPHY_EST_FAIL",
          cv.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "ERR_CAMERA_PARAMS_ADJUST_FAIL"}


def stitch(files, mode):
    imgs = [cvutil.load(f) for f in files]
    stitcher = cv.Stitcher.create(mode)
    start = time.perf_counter()
    status, pano = stitcher.stitch(imgs)
    seconds = time.perf_counter() - start
    return status, pano, imgs, seconds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*", help="images to stitch (default: every test set)")
    p.add_argument("--mode", choices=["panorama", "scans"], default="panorama",
                   help="panorama or scans (default panorama)")
    p.add_argument("--output", default=None, help="result file name in output/ (default task1_3_<set>_pano.jpg)")
    p.add_argument("--headless", action="store_true", help="do not open windows, only save results to output/")
    args = p.parse_args()
    mode = cv.Stitcher_PANORAMA if args.mode == "panorama" else cv.Stitcher_SCANS

    sets = {cvutil.stem(args.images[0]): args.images} if args.images else TEST_SETS
    for name, files in sets.items():
        status, pano, imgs, seconds = stitch(files, mode)
        sizes = " ".join(f"{im.shape[1]}x{im.shape[0]}" for im in imgs)
        if status != cv.Stitcher_OK:
            print(f"{name}: can't stitch images, error code = {status} ({STATUS.get(status, '?')})")
            continue
        print(f"{name}: {len(imgs)} images ({sizes}) -> panorama {pano.shape[1]}x{pano.shape[0]} "
              f"in {seconds:.1f} s")
        filename = args.output or f"task1_3_{name}_pano.jpg"
        cvutil.show(f"Panorama {name}", pano, filename, args.headless)
    if not args.headless:
        cv.waitKey()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
