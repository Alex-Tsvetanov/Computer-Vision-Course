"""Task 2: epipolar geometry and depth from a stereo pair with StereoBM and StereoSGBM.

Following https://learnopencv.com/introduction-to-epipolar-geometry-and-stereo-vision :
  1. epipolar geometry: SIFT matches (ratio test 0.7) -> fundamental matrix (cv.findFundamentalMat, LMEDS)
     -> epipolar lines of 15 inlier matches drawn in both images (cv.computeCorrespondEpilines).
     Aloe is an already rectified pair, so the lines must come out horizontal;
  2. disparity: cv.StereoBM (gray, block 15) and cv.StereoSGBM (colour, block 5), 224 disparities
     (the true disparities of Aloe reach 211 px);
  3. depth: Z = f * B / d. The focal length f and baseline B of the pair are not given, so by default the depth is
     only relative (1 / d); with --focal (px) and --baseline (mm) it is in mm. Near = bright/red, far = dark/blue.
If a ground-truth disparity map <left>GT.png exists (data/aloeGT.png, from opencv/samples/data), each disparity map
is scored: coverage (valid pixels where the ground truth is known) and the share of valid pixels whose error is
more than 1 or 2 px.

Interactive mode: trackbars for the StereoBM parameters, as in the learnopencv article; click a pixel to print
its disparity and depth.
"""
import os

import numpy as np
import cv2 as cv

import cvutil


def draw_epilines(img1, img2, lines, pts1, pts2):
    """img1 - image on which we draw the epilines for the points in img2 (learnopencv drawlines)."""
    _, c = img1.shape[:2]
    for i, (r, pt1, pt2) in enumerate(zip(lines, pts1, pts2)):
        color = ((i * 67 + 40) % 256, (i * 137 + 80) % 256, (i * 199 + 120) % 256)
        x0, y0 = map(int, [0, -r[2] / r[1]])
        x1, y1 = map(int, [c, -(r[2] + r[0] * c) / r[1]])
        cv.line(img1, (x0, y0), (x1, y1), color, 2, cv.LINE_AA)
        cv.circle(img1, tuple(int(v) for v in pt1), 8, color, -1)
        cv.circle(img2, tuple(int(v) for v in pt2), 8, color, -1)


def epipolar(left, right, headless):
    gray1 = cv.cvtColor(left, cv.COLOR_BGR2GRAY)
    gray2 = cv.cvtColor(right, cv.COLOR_BGR2GRAY)
    sift = cv.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # brute-force kNN matching (deterministic, unlike FLANN) and Lowe's ratio test
    matches = cv.BFMatcher(cv.NORM_L2).knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.7 * n.distance]
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

    cv.setRNGSeed(0)  # LMEDS samples random point subsets
    F, mask = cv.findFundamentalMat(pts1, pts2, cv.FM_LMEDS)
    inl = mask.ravel() == 1
    pts1, pts2 = pts1[inl], pts2[inl]
    dy = np.abs(pts1[:, 1] - pts2[:, 1])
    print(f"SIFT: {len(kp1)} / {len(kp2)} keypoints, {len(good)} good matches, {inl.sum()} inliers of F")
    print("F =\n" + "\n".join("  " + " ".join(f"{v:12.4g}" for v in row) for row in F))
    print(f"inliers: median |y_left - y_right| = {np.median(dy):.2f} px (0 for a rectified pair)")

    # epipolar lines of 15 evenly spaced inliers, drawn in the other image
    idx = np.linspace(0, len(pts1) - 1, 15).astype(int)
    p1, p2 = pts1[idx], pts2[idx]
    lines1 = cv.computeCorrespondEpilines(p2.reshape(-1, 1, 2), 2, F).reshape(-1, 3)
    lines2 = cv.computeCorrespondEpilines(p1.reshape(-1, 1, 2), 1, F).reshape(-1, 3)
    slopes = np.degrees(np.arctan2(-np.r_[lines1[:, 0], lines2[:, 0]], np.r_[lines1[:, 1], lines2[:, 1]]))
    print(f"epipolar lines: max |angle to horizontal| = {np.max(np.abs((slopes + 90) % 180 - 90)):.2f} deg")
    img1, img2 = left.copy(), right.copy()
    draw_epilines(img1, img2, lines1, p1, p2)
    draw_epilines(img2, img1, lines2, p2, p1)
    both = cv.resize(np.hstack([img1, img2]), None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    cvutil.show("Epipolar lines (left | right)", both, "task2_epilines.png", headless)


def colour_disparity(disp, num_disparities):
    vis = np.clip(disp * (255.0 / num_disparities), 0, 255).astype(np.uint8)
    vis = cv.applyColorMap(vis, cv.COLORMAP_JET)
    vis[disp <= 0] = 0
    return vis


def depth_map(disp, focal, baseline):
    """Z = f * B / d (mm) if f and B are known, otherwise 1 / d; 0 where the disparity is invalid."""
    depth = np.zeros_like(disp)
    valid = disp > 0
    depth[valid] = (focal * baseline if focal > 0 and baseline > 0 else 1.0) / disp[valid]
    return depth


def colour_depth(depth):
    valid = depth > 0
    vis = np.zeros(depth.shape, np.uint8)
    if valid.any():
        lo, hi = np.percentile(depth[valid], [1, 99])
        # near = 255 (red), far = 0 (blue)
        vis[valid] = np.clip(255 * (hi - depth[valid]) / (hi - lo), 0, 255).astype(np.uint8)
    vis = cv.applyColorMap(vis, cv.COLORMAP_JET)
    vis[~valid] = 0
    return vis


def score(name, disp, gt):
    if gt is None:
        return
    known = gt > 0
    valid = (disp > 0) & known
    err = np.abs(disp - gt)[valid]
    print(f"{name:<6} coverage {valid.sum() / known.sum() * 100:5.1f}%   error > 1 px: {np.mean(err > 1) * 100:5.1f}%"
          f"   error > 2 px: {np.mean(err > 2) * 100:5.1f}%   mean abs. error {err.mean():.2f} px")


def main():
    p = cvutil.parser(__doc__, "aloeL.jpg")
    p.add_argument("--right", default=None, help="right image (default: the left name with L -> R)")
    p.add_argument("--num-disparities", type=int, default=224, help="multiple of 16 (default 224)")
    p.add_argument("--focal", type=float, default=0, help="focal length in px (default: unknown, relative depth)")
    p.add_argument("--baseline", type=float, default=0, help="baseline in mm (default: unknown, relative depth)")
    args = p.parse_args()

    left = cvutil.load(args.image)
    right = cvutil.load(args.right or os.path.join(os.path.dirname(args.image),
                                                   os.path.basename(args.image).replace("L.", "R.")))
    gt_name = os.path.basename(args.image).replace("L.jpg", "GT.png").replace("L.png", "GT.png")
    gt_path = os.path.join(cvutil.DATA_DIR, gt_name)
    gt = cv.imread(gt_path, cv.IMREAD_GRAYSCALE).astype(np.float32) if os.path.exists(gt_path) else None
    nd = args.num_disparities

    # --- 1. epipolar geometry
    epipolar(left, right, args.headless)

    # --- 2. disparity
    grayL = cv.cvtColor(left, cv.COLOR_BGR2GRAY)
    grayR = cv.cvtColor(right, cv.COLOR_BGR2GRAY)
    stereo_bm = cv.StereoBM_create(numDisparities=nd, blockSize=15)
    disp_bm = stereo_bm.compute(grayL, grayR).astype(np.float32) / 16.0  # fixed point, 4 fractional bits

    block = 5
    stereo_sgbm = cv.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=block,
                                       P1=8 * 3 * block ** 2, P2=32 * 3 * block ** 2, disp12MaxDiff=1,
                                       uniquenessRatio=10, speckleWindowSize=100, speckleRange=2)
    disp_sgbm = stereo_sgbm.compute(left, right).astype(np.float32) / 16.0

    for name, d in (("BM", disp_bm), ("SGBM", disp_sgbm)):
        v = d[d > 0]
        print(f"{name:<6} disparity range {v.min():.1f} .. {v.max():.1f} px, median {np.median(v):.1f} px")
    score("BM", disp_bm, gt)
    score("SGBM", disp_sgbm, gt)

    half = dict(fx=0.5, fy=0.5, interpolation=cv.INTER_NEAREST)
    cvutil.show("Disparity StereoBM", cv.resize(colour_disparity(disp_bm, nd), None, **half),
                "task2_disparity_bm.png", args.headless)
    cvutil.show("Disparity StereoSGBM", cv.resize(colour_disparity(disp_sgbm, nd), None, **half),
                "task2_disparity_sgbm.png", args.headless)
    if gt is not None:
        cvutil.save("task2_disparity_gt.png", cv.resize(colour_disparity(gt, nd), None, **half))

    # --- 3. depth
    depth = depth_map(disp_sgbm, args.focal, args.baseline)
    unit = "mm" if args.focal > 0 and args.baseline > 0 else "(relative, 1/d)"
    v = depth[depth > 0]
    print(f"depth (SGBM) {unit}: near {np.percentile(v, 1):.4g}, median {np.median(v):.4g}, "
          f"far {np.percentile(v, 99):.4g}")
    cvutil.show("Depth (SGBM)", cv.resize(colour_depth(depth), None, **half), "task2_depth_sgbm.png", args.headless)

    if args.headless:
        return

    # Interactive: StereoBM parameters on trackbars (learnopencv), click to read disparity / depth
    win = "Disparity StereoBM"

    def on_mouse(event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN:
            xs, ys = 2 * x, 2 * y
            print(f"({xs}, {ys}): BM d = {disp_bm[ys, xs]:.1f}, SGBM d = {disp_sgbm[ys, xs]:.1f}, "
                  f"depth = {depth[ys, xs]:.4g} {unit}")

    def update(_=0):
        nonlocal disp_bm
        stereo_bm.setNumDisparities(max(1, cv.getTrackbarPos("numDisparities", win)) * 16)
        stereo_bm.setBlockSize(cv.getTrackbarPos("blockSize", win) * 2 + 5)
        stereo_bm.setUniquenessRatio(cv.getTrackbarPos("uniquenessRatio", win))
        stereo_bm.setSpeckleWindowSize(cv.getTrackbarPos("speckleWindowSize", win) * 2)
        stereo_bm.setSpeckleRange(cv.getTrackbarPos("speckleRange", win))
        stereo_bm.setTextureThreshold(cv.getTrackbarPos("textureThreshold", win))
        disp_bm = stereo_bm.compute(grayL, grayR).astype(np.float32) / 16.0
        cv.imshow(win, cv.resize(colour_disparity(disp_bm, stereo_bm.getNumDisparities()), None, **half))

    cv.createTrackbar("numDisparities", win, nd // 16, 20, update)
    cv.createTrackbar("blockSize", win, 5, 25, update)
    cv.createTrackbar("uniquenessRatio", win, 15, 100, update)
    cv.createTrackbar("speckleWindowSize", win, 0, 50, update)
    cv.createTrackbar("speckleRange", win, 0, 100, update)
    cv.createTrackbar("textureThreshold", win, 10, 100, update)
    cv.setMouseCallback(win, on_mouse)
    cv.setMouseCallback("Depth (SGBM)", on_mouse)
    update()
    print("move the trackbars, click a pixel, press any key to exit")
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
