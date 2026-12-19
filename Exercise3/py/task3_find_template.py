"""Task 3 (independent): find every occurrence of a template in an image.

Two methods, run one after the other (--method tm | contour | both):

1. Template matching (cv.matchTemplate, TM_CCOEFF_NORMED by default) on grayscale images.
   * multi-scale: the template is resized to every scale in --min-scale .. --max-scale (step --scale-step);
   * every position whose score is at least --thresh is a candidate (not only the global maximum);
   * non-maximum suppression: candidates are taken best score first, and a candidate is dropped if its box
     overlaps an already kept box by more than --nms (intersection over union), across all scales.
2. Contour matching (cv.matchShapes, Hu moment invariants): the template and the image are binarized with the
   same threshold (Otsu on the template; the object is whichever side of the threshold the template's border
   is not), the largest outer contour of the template is compared with every outer contour of the image of at
   least --min-area px. Contours with distance <= --shape-thresh are matches. Hu moments are invariant to
   translation, scale and rotation, so this finds rotated copies that template matching misses.

Output: a table of the matches, task3_<image>_matches.csv and annotated images
(task3_<image>_tm.png, task3_<image>_contours.png, task3_<image>_result.png with both).

Examples:
    python task3_find_template.py                                   # letter "p" in a page of text
    python task3_find_template.py map.png --templ pin.png --thresh 0.7 --min-scale 0.6 --max-scale 1.4 \\
        --shape-thresh 0.1 --min-area 100
"""
import math

import numpy as np
import cv2 as cv

import cvutil

TM_METHODS = {"ccoeff": cv.TM_CCOEFF_NORMED, "ccorr": cv.TM_CCORR_NORMED, "sqdiff": cv.TM_SQDIFF_NORMED}


def scales_list(lo, hi, step):
    n = int(math.floor((hi - lo) / step + 1e-9)) + 1 if hi > lo else 1
    return [lo + k * step for k in range(n)]


def iou(a, b):
    """Intersection over union of two boxes (x, y, w, h)."""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter)


def nms(candidates, overlap):
    """Greedy non-maximum suppression. candidates: (score, x, y, w, h, scale), any order."""
    order = sorted(range(len(candidates)), key=lambda i: -candidates[i][0])     # stable: ties keep scan order
    kept = []
    for i in order:
        c = candidates[i]
        if all(iou(c[1:5], k[1:5]) <= overlap for k in kept):
            kept.append(c)
    return kept


def template_matching(gray, templ, method, thresh, scales, overlap):
    candidates = []
    th0, tw0 = templ.shape[:2]
    for s in scales:
        tw, th = int(math.floor(tw0 * s + 0.5)), int(math.floor(th0 * s + 0.5))
        if tw < 3 or th < 3 or tw > gray.shape[1] or th > gray.shape[0]:
            continue
        interp = cv.INTER_AREA if s < 1 else cv.INTER_LINEAR
        t = templ if (tw, th) == (tw0, th0) else cv.resize(templ, (tw, th), interpolation=interp)
        res = cv.matchTemplate(gray, t, method)
        if method == cv.TM_SQDIFF_NORMED:
            res = 1 - res                       # make "higher = better" for every method
        ys, xs = np.nonzero(res >= thresh)      # row-major scan order, as in the C++ version
        for x, y in zip(xs, ys):
            candidates.append((float(res[y, x]), int(x), int(y), tw, th, s))
    return nms(candidates, overlap), len(candidates)


def binarize(gray, templ):
    """Binarize both with Otsu's threshold of the template; the object is the side the border is not on."""
    t, _ = cv.threshold(templ, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    border = np.concatenate([templ[0, :], templ[-1, :], templ[:, 0], templ[:, -1]]).astype(np.float64)
    flags = cv.THRESH_BINARY_INV if border.mean() > t else cv.THRESH_BINARY
    _, templ_bw = cv.threshold(templ, t, 255, flags)
    _, gray_bw = cv.threshold(gray, t, 255, flags)
    return t, flags == cv.THRESH_BINARY_INV, templ_bw, gray_bw


def contour_matching(gray, templ, shape_thresh, min_area):
    t, dark, templ_bw, gray_bw = binarize(gray, templ)
    tc, _ = cv.findContours(templ_bw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    templ_contour = max(tc, key=cv.contourArea)
    templ_area = cv.contourArea(templ_contour)
    contours, _ = cv.findContours(gray_bw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    matches, tested = [], 0
    for c in contours:
        area = cv.contourArea(c)
        if area < min_area:
            continue
        tested += 1
        d = cv.matchShapes(templ_contour, c, cv.CONTOURS_MATCH_I1, 0)
        if d <= shape_thresh:
            m = cv.moments(c)
            matches.append((d, m["m10"] / m["m00"], m["m01"] / m["m00"], area,
                            math.sqrt(area / templ_area), cv.boundingRect(c), c))
    matches.sort(key=lambda m: m[0])
    return matches, tested, t, dark, gray_bw, templ_area


def main():
    p = cvutil.parser(__doc__, "imageTextN.png")
    p.add_argument("--templ", default="text_p.png", help="template image (default ../data/text_p.png)")
    p.add_argument("--method", choices=["tm", "contour", "both"], default="both")
    p.add_argument("--tm-method", choices=list(TM_METHODS), default="ccoeff",
                   help="normalized matchTemplate method (default ccoeff = TM_CCOEFF_NORMED)")
    p.add_argument("--thresh", type=float, default=0.8, help="minimum template matching score (default 0.8)")
    p.add_argument("--min-scale", type=float, default=1.0)
    p.add_argument("--max-scale", type=float, default=1.0)
    p.add_argument("--scale-step", type=float, default=0.1)
    p.add_argument("--nms", type=float, default=0.3, help="max. overlap (IoU) of two kept boxes (default 0.3)")
    p.add_argument("--shape-thresh", type=float, default=0.15, help="max. matchShapes distance (default 0.15)")
    p.add_argument("--min-area", type=float, default=15, help="smallest contour compared, px (default 15)")
    p.add_argument("--zoom", type=int, default=1, help="enlarge the result images (default 1)")
    args = p.parse_args()

    src = cvutil.load(args.image)
    templ_src = cvutil.load(args.templ)
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    templ = cv.cvtColor(templ_src, cv.COLOR_BGR2GRAY)
    name = cvutil.stem(args.image)
    z = args.zoom

    def zoomed(img):
        return cv.resize(img, None, fx=z, fy=z, interpolation=cv.INTER_CUBIC) if z > 1 else img.copy()

    print(f"{name} ({gray.shape[1]}x{gray.shape[0]}), template {cvutil.stem(args.templ)} "
          f"({templ.shape[1]}x{templ.shape[0]})")
    tm_img, ct_img, both = zoomed(src), zoomed(src), zoomed(src)
    rows = []
    tm_boxes, ct_boxes = [], []          # (x, y, w, h) and (cx, cy, (x, y, w, h)) for the combined count

    if args.method in ("tm", "both"):
        scales = scales_list(args.min_scale, args.max_scale, args.scale_step)
        matches, n_cand = template_matching(gray, templ, TM_METHODS[args.tm_method], args.thresh,
                                              scales, args.nms)
        matches.sort(key=lambda m: (m[2], m[1]))                    # print top-to-bottom, left-to-right
        print(f"template matching ({args.tm_method}, score >= {args.thresh}, scales "
              + " ".join(f"{s:.2f}" for s in scales) + f"): {n_cand} candidates, "
              f"{len(matches)} matches after NMS (IoU <= {args.nms})")
        print(f"  {'#':>3} {'x':>5} {'y':>5} {'w':>4} {'h':>4} {'scale':>6} {'score':>7}")
        for i, (score, x, y, w, h, s) in enumerate(matches, 1):
            print(f"  {i:>3} {x:>5} {y:>5} {w:>4} {h:>4} {s:>6.2f} {score:>7.3f}")
            rows.append(f"tm,{i},{x},{y},{w},{h},{s:.2f},{score:.4f}")
            tm_boxes.append((x, y, w, h))
            for img in (tm_img, both):
                cv.rectangle(img, (x * z - 1, y * z - 1), ((x + w) * z, (y + h) * z), (0, 180, 0), 2 if z > 1 or h > 20 else 1)
            if h * z >= 30:
                cvutil.put_label(tm_img, f"{score:.2f}", (x * z, y * z - 4), 0.45, (0, 120, 0))
        cvutil.put_label(tm_img, f"template matching: {len(matches)} matches", (10, tm_img.shape[0] - 10), 0.6, (0, 120, 0))

    if args.method in ("contour", "both"):
        matches, tested, t, dark, gray_bw, templ_area = contour_matching(gray, templ, args.shape_thresh, args.min_area)
        print(f"contour matching (Otsu threshold of the template {t:.0f}, {'dark' if dark else 'light'} objects, "
              f"template area {templ_area:.0f} px, I1 distance <= {args.shape_thresh}): "
              f"{tested} contours of >= {args.min_area:g} px compared, {len(matches)} matches")
        matches.sort(key=lambda m: (m[5][1], m[5][0]))
        print(f"  {'#':>3} {'cx':>7} {'cy':>7} {'area':>7} {'scale':>6} {'dist.':>7}")
        for i, (d, cx, cy, area, s, (x, y, w, h), c) in enumerate(matches, 1):
            print(f"  {i:>3} {cx:>7.1f} {cy:>7.1f} {area:>7.0f} {s:>6.2f} {d:>7.4f}")
            rows.append(f"contour,{i},{x},{y},{w},{h},{s:.2f},{d:.4f}")
            ct_boxes.append((cx, cy, (x, y, w, h)))
            for img in (ct_img, both):
                cv.drawContours(img, [c * z], -1, (255, 0, 255), 2 if z > 1 or h > 20 else 1, cv.LINE_AA)
            if h * z >= 30:
                cvutil.put_label(ct_img, f"{d:.3f}", (x * z, y * z - 4), 0.45, (160, 0, 160))
        cvutil.put_label(ct_img, f"contour matching: {len(matches)} matches", (10, ct_img.shape[0] - 10), 0.6, (160, 0, 160))
        cvutil.save(f"task3_{name}_binary.png", gray_bw)

    if args.method == "both":
        # a contour match is a new object unless its centroid lies in a box found by template matching
        extra = [b for cx, cy, b in ct_boxes
                 if not any(x <= cx < x + w and y <= cy < y + h for x, y, w, h in tm_boxes)]
        total = len(tm_boxes) + len(extra)
        print(f"combined: {total} objects ({len(tm_boxes)} by template matching, "
              f"{len(extra)} more by contour matching only)")
        cvutil.put_label(both, f"{total} matches (green: template, magenta: contour)", (10, both.shape[0] - 10), 0.6)
    else:
        n = len(tm_boxes) if args.method == "tm" else len(ct_boxes)
        cvutil.put_label(both, f"{n} matches", (10, both.shape[0] - 10), 0.6)

    with open(cvutil.save_path(f"task3_{name}_matches.csv"), "w") as f:
        f.write("method,id,x,y,w,h,scale,score_or_distance\n")
        f.write("".join(r + "\n" for r in rows))
    print(f"saved output/task3_{name}_matches.csv")

    if args.method in ("tm", "both"):
        cvutil.show("Template matching", tm_img, f"task3_{name}_tm.png", args.headless)
    if args.method in ("contour", "both"):
        cvutil.show("Contour matching", ct_img, f"task3_{name}_contours.png", args.headless)
    cvutil.show("Template", templ_src, f"task3_{name}_template.png", args.headless)
    cvutil.show("Result", both, f"task3_{name}_result.png", args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
