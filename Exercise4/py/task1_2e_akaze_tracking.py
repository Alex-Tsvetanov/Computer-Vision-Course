"""Task 1.2e: AKAZE and ORB planar tracking.

Python port of https://docs.opencv.org/4.8.0/dc/d16/tutorial_akaze_tracking.html
The object is the bounding box in the first frame. In every later frame both detectors find keypoints,
match them to the first frame (Hamming, ratio test 0.8), fit a homography with RANSAC (2.5 px) and map the
box with it; the box is drawn when there are at least 100 inliers. ORB gets as many features as AKAZE
found in the first frame, as in the tutorial.

Input: a video file and --bb x,y,w,h (in interactive mode the box can be selected with the mouse).
Without a video, a synthetic 60-frame sequence is used: graf1.png seen by a camera that rotates, zooms
out and tilts. Its true homography is known, so the tracked box can be compared with the true one.
"""
import time

import numpy as np
import cv2 as cv

import cvutil

AKAZE_THRESH = 3e-4       # AKAZE detection threshold set to locate about 1000 keypoints
RANSAC_THRESH = 2.5       # RANSAC inlier threshold
NN_MATCH_RATIO = 0.8      # nearest-neighbour matching ratio
BB_MIN_INLIERS = 100      # minimal number of inliers to draw the bounding box
STATS_UPDATE_PERIOD = 10  # on-screen statistics are updated every 10 frames

FRAME_W, FRAME_H, N_FRAMES = 640, 480, 60
SYNTHETIC_BB = (200, 140, 240, 200)


class Stats:
    def __init__(self, matches=0, inliers=0, ratio=0.0, keypoints=0, fps=0.0):
        self.matches, self.inliers, self.ratio, self.keypoints, self.fps = matches, inliers, ratio, keypoints, fps

    def __add__(self, o):
        return Stats(self.matches + o.matches, self.inliers + o.inliers, self.ratio + o.ratio,
                     self.keypoints + o.keypoints, self.fps + o.fps)

    def __truediv__(self, n):
        return Stats(self.matches / n, self.inliers / n, self.ratio / n, self.keypoints / n, self.fps / n)


def draw_bounding_box(image, bb):
    for i in range(len(bb)):
        a, b = bb[i], bb[(i + 1) % len(bb)]
        cv.line(image, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 0, 255), 2)


def draw_statistics(image, stats):
    font = cv.FONT_HERSHEY_PLAIN
    rows = [f"Matches: {stats.matches}", f"Inliers: {stats.inliers}", f"Inlier ratio: {stats.ratio:.2f}",
            f"FPS: {stats.fps:.2f}"]
    for i, s in enumerate(rows):
        y = image.shape[0] - (len(rows) - i) * 15 - 5
        cv.putText(image, s, (0, y), font, 1, (0, 0, 0), 3)
        cv.putText(image, s, (0, y), font, 1, (0, 255, 0), 1)


class Tracker:
    def __init__(self, detector, matcher):
        self.detector, self.matcher = detector, matcher

    def set_first_frame(self, frame, bb):
        self.first_frame = frame.copy()
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv.fillPoly(mask, [np.int32(bb)], 255)
        self.first_kp, self.first_desc = self.detector.detectAndCompute(self.first_frame, mask)
        self.object_bb = np.float32(bb)
        return Stats(keypoints=len(self.first_kp))

    def process(self, frame):
        """Returns (drawn result, stats, mapped bounding box or None)."""
        start = time.perf_counter()
        kp, desc = self.detector.detectAndCompute(frame, None)
        stats = Stats(keypoints=len(kp))

        matched1, matched2 = [], []
        if desc is not None and len(kp) >= 2:
            for m in self.matcher.knnMatch(self.first_desc, desc, 2):
                if len(m) == 2 and m[0].distance < NN_MATCH_RATIO * m[1].distance:
                    matched1.append(self.first_kp[m[0].queryIdx])
                    matched2.append(kp[m[0].trainIdx])
        stats.matches = len(matched1)

        homography = None
        if len(matched1) >= 4:
            homography, inlier_mask = cv.findHomography(np.float32([k.pt for k in matched1]),
                                                        np.float32([k.pt for k in matched2]),
                                                        cv.RANSAC, RANSAC_THRESH)
        if homography is None:
            stats.fps = 1.0 / (time.perf_counter() - start)
            return cv.hconcat([self.first_frame, frame]), stats, None

        inliers1, inliers2, inlier_matches = [], [], []
        for i in range(len(matched1)):
            if inlier_mask[i]:
                inlier_matches.append(cv.DMatch(len(inliers1), len(inliers2), 0))
                inliers1.append(matched1[i])
                inliers2.append(matched2[i])
        stats.inliers = len(inliers1)
        stats.ratio = stats.inliers / stats.matches

        new_bb = cv.perspectiveTransform(self.object_bb.reshape(-1, 1, 2), homography).reshape(-1, 2)
        frame_with_bb = frame.copy()
        if stats.inliers >= BB_MIN_INLIERS:
            draw_bounding_box(frame_with_bb, new_bb)
        res = cv.drawMatches(self.first_frame, inliers1, frame_with_bb, inliers2, inlier_matches, None,
                             matchColor=(255, 0, 0), singlePointColor=(255, 0, 0))
        stats.fps = 1.0 / (time.perf_counter() - start)
        return res, stats, new_bb


def synthetic_homography(t):
    """Scene (graf1.png) -> frame t: the camera rotates by up to 25 deg, zooms out to 0.7 and tilts."""
    s = t / (N_FRAMES - 1)
    angle, scale = np.deg2rad(25 * s), 1 - 0.3 * s
    cx, cy = 400 + 20 * s, 320 - 15 * s
    to_origin = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float64)
    rot = np.array([[scale * np.cos(angle), -scale * np.sin(angle), 0],
                    [scale * np.sin(angle), scale * np.cos(angle), 0], [0, 0, 1]], np.float64)
    tilt = np.array([[1, 0, 0], [0, 1, 0], [3e-4 * s, 0, 1]], np.float64)
    to_frame = np.array([[1, 0, FRAME_W / 2], [0, 1, FRAME_H / 2], [0, 0, 1]], np.float64)
    return to_frame @ tilt @ rot @ to_origin


def synthetic_frames(scene):
    for t in range(N_FRAMES):
        H = synthetic_homography(t)
        yield cv.warpPerspective(scene, H, (FRAME_W, FRAME_H), flags=cv.INTER_LINEAR,
                                 borderMode=cv.BORDER_CONSTANT), H


def video_frames(path):
    cap = cv.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open the video: {path}")
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame, None


def bb_corners(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def main():
    p = cvutil.parser(__doc__, None)
    p.add_argument("video", nargs="?", help="input video (default: synthetic sequence from graf1.png)")
    p.add_argument("--bb", help="object bounding box in the first frame: x,y,w,h")
    args = p.parse_args()

    if args.video:
        frames = video_frames(cvutil.data_path(args.video))
        name = cvutil.stem(args.video)
    else:
        frames = synthetic_frames(cvutil.load("graf1.png"))
        name = "synthetic"

    frame, H0 = next(frames)
    if args.bb:
        bb = bb_corners(*[int(v) for v in args.bb.split(",")])
    elif args.video and not args.headless:
        x, y, w, h = cv.selectROI("Select the object", frame)
        cv.destroyWindow("Select the object")
        bb = bb_corners(x, y, w, h)
    elif args.video:
        raise SystemExit("--bb x,y,w,h is needed for a video in --headless mode")
    else:
        bb = bb_corners(*SYNTHETIC_BB)

    akaze = cv.AKAZE_create()
    akaze.setThreshold(AKAZE_THRESH)
    orb = cv.ORB_create()
    matcher = cv.DescriptorMatcher_create("BruteForce-Hamming")
    akaze_tracker = Tracker(akaze, matcher)
    orb_tracker = Tracker(orb, matcher)

    stats = akaze_tracker.set_first_frame(frame, bb)
    print(f"{name}: {stats.keypoints} AKAZE keypoints in the first frame's box")
    orb.setMaxFeatures(stats.keypoints)
    orb_tracker.set_first_frame(frame, bb)

    akaze_total, orb_total = Stats(), Stats()
    akaze_draw, orb_draw = Stats(), Stats()
    errors = {"akaze": [], "orb": []}
    writer = None
    n = 0
    first_inv = None if H0 is None else np.linalg.inv(H0)
    for i, (frame, H) in enumerate(frames, start=1):
        akaze_res, akaze_stats, akaze_bb = akaze_tracker.process(frame)
        orb_res, orb_stats, orb_bb = orb_tracker.process(frame)
        akaze_total += akaze_stats
        orb_total += orb_stats
        n += 1
        if H is not None:  # synthetic: compare with the true box
            true_bb = cv.perspectiveTransform(np.float32(bb).reshape(-1, 1, 2), H @ first_inv).reshape(-1, 2)
            for key, tracked in (("akaze", akaze_bb), ("orb", orb_bb)):
                if tracked is not None:
                    errors[key].append(float(np.mean(np.linalg.norm(tracked - true_bb, axis=1))))
        if (i - 1) % STATS_UPDATE_PERIOD == 0:
            akaze_draw, orb_draw = akaze_stats, orb_stats
        draw_statistics(akaze_res, akaze_draw)
        draw_statistics(orb_res, orb_draw)
        res_frame = cv.vconcat([akaze_res, orb_res])

        if writer is None:
            writer = cv.VideoWriter(cvutil.save_path(f"task1_2e_tracking_{name}.avi"),
                                    cv.VideoWriter_fourcc(*"MJPG"), 15, (res_frame.shape[1], res_frame.shape[0]))
        writer.write(res_frame)
        if i % 20 == 0:
            cvutil.save(f"task1_2e_tracking_{name}_{i:03d}.png", res_frame)
        if not args.headless:
            cv.imshow("AKAZE (top) and ORB (bottom)", res_frame)
            if cv.waitKey(30) in (27, ord("q")):
                break
    if writer is not None:
        cvutil.save(f"task1_2e_tracking_{name}_last.png", res_frame)
        writer.release()
        print(f"saved output/task1_2e_tracking_{name}.avi")

    # FPS depends on the machine, so it is printed but not part of the comparison
    for title, total in (("AKAZE", akaze_total), ("ORB", orb_total)):
        avg = total / max(n, 1)
        print(f"{title}  frames {n}  matches {avg.matches:.1f}  inliers {avg.inliers:.1f}  "
              f"inlier ratio {avg.ratio:.2f}  keypoints {avg.keypoints:.1f}  fps {avg.fps:.0f}")
    for key, title in (("akaze", "AKAZE"), ("orb", "ORB")):
        if errors[key]:
            print(f"{title}  box corner error vs ground truth: mean {np.mean(errors[key]):.2f} px, "
                  f"max {np.max(errors[key]):.2f} px over {len(errors[key])} frames")
    if not args.headless:
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
