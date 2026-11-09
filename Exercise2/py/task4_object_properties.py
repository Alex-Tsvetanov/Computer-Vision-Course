"""Task 4 (independent): find and count the objects in an image and measure each one.

    input -> grayscale -> threshold -> external contours -> per-object properties

For every object (contour properties tutorial, d1/d32/tutorial_py_contour_properties):
    center              (cx, cy) from the image moments, m10/m00 and m01/m00
    aspect ratio        bounding rect width / height
    extent              contour area / bounding rect area
    solidity            contour area / convex hull area
    equivalent diameter diameter of the circle with the same area, sqrt(4 * area / pi)
    orientation         angle of the fitted ellipse (needs at least 5 contour points)
    mean intensity      mean gray level of the object's own pixels (holes excluded)

Examples:
    python task4_object_properties.py                                # colored shapes on black
    python task4_object_properties.py ../data/pic1.png --invert      # black shapes on white
"""
import math

import numpy as np
import cv2 as cv

import cvutil

FIELDS = ["id", "cx", "cy", "area", "aspect_ratio", "extent", "solidity",
          "equivalent_diameter", "orientation", "mean_intensity"]


def object_properties(cnt, gray, binary):
    m = cv.moments(cnt)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]

    area = cv.contourArea(cnt)
    x, y, w, h = cv.boundingRect(cnt)
    hull_area = cv.contourArea(cv.convexHull(cnt))
    orientation = cv.fitEllipse(cnt)[2] if len(cnt) >= 5 else float("nan")

    # The filled contour also covers holes (a ring, a frame); keep only the object's pixels
    mask = np.zeros(gray.shape, np.uint8)
    cv.drawContours(mask, [cnt], 0, 255, cv.FILLED)
    mask = cv.bitwise_and(mask, binary)
    mean_intensity = cv.mean(gray, mask=mask)[0]

    return {
        "cx": cx, "cy": cy, "area": area,
        "aspect_ratio": w / h,
        "extent": area / (w * h),
        "solidity": area / hull_area,
        "equivalent_diameter": math.sqrt(4 * area / math.pi),
        "orientation": orientation,
        "mean_intensity": mean_intensity,
    }


def main():
    p = cvutil.parser(__doc__, "detect_blob.png")
    p.add_argument("--thresh", type=int, default=10, help="binarization threshold, 0 = Otsu (default 10)")
    p.add_argument("--invert", action="store_true", help="objects are darker than the background")
    p.add_argument("--min-area", type=float, default=50, help="ignore smaller contours (default 50 px)")
    args = p.parse_args()

    src = cvutil.load(args.image)
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    flags = cv.THRESH_BINARY_INV if args.invert else cv.THRESH_BINARY
    if args.thresh == 0:
        flags |= cv.THRESH_OTSU
    t, binary = cv.threshold(gray, args.thresh, 255, flags)

    contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv.contourArea(c) >= args.min_area]
    # number the objects top-to-bottom, then left-to-right
    contours.sort(key=lambda c: (cv.boundingRect(c)[1], cv.boundingRect(c)[0]))

    objects = [dict(id=i + 1, **object_properties(c, gray, binary)) for i, c in enumerate(contours)]

    name = cvutil.stem(args.image)
    print(f"{name}: threshold {t:.0f}, {len(objects)} objects")
    print(f"{'id':>3} {'cx':>7} {'cy':>7} {'area':>8} {'aspect':>7} {'extent':>7} {'solid.':>7} "
          f"{'eq.diam':>8} {'orient.':>8} {'mean':>7}")
    for o in objects:
        print(f"{o['id']:>3} {o['cx']:>7.1f} {o['cy']:>7.1f} {o['area']:>8.0f} {o['aspect_ratio']:>7.2f} "
              f"{o['extent']:>7.2f} {o['solidity']:>7.2f} {o['equivalent_diameter']:>8.1f} "
              f"{o['orientation']:>8.1f} {o['mean_intensity']:>7.1f}")

    with open(cvutil.save_path(f"task4_{name}_objects.csv"), "w") as f:
        f.write(",".join(FIELDS) + "\n")
        for o in objects:
            f.write(",".join(str(o["id"]) if k == "id" else f"{o[k]:.4f}" for k in FIELDS) + "\n")
    print(f"saved output/task4_{name}_objects.csv")

    annotated = src.copy()
    cv.drawContours(annotated, contours, -1, (0, 0, 255), 2)
    for o, c in zip(objects, contours):
        center = (int(round(o["cx"])), int(round(o["cy"])))
        cv.circle(annotated, center, 3, (255, 0, 0), -1)
        if not math.isnan(o["orientation"]):
            # the fitted ellipse's major axis; fitEllipse measures the angle of its first axis from the x axis
            (_, _), (ma, mb), angle = cv.fitEllipse(c)
            if ma < mb:
                angle += 90
            r = min(max(ma, mb) / 2, 40)
            dx, dy = r * math.cos(math.radians(angle)), r * math.sin(math.radians(angle))
            cv.line(annotated, (int(round(o["cx"] - dx)), int(round(o["cy"] - dy))),
                    (int(round(o["cx"] + dx)), int(round(o["cy"] + dy))), (255, 0, 0), 1, cv.LINE_AA)
        label = str(o["id"])
        org = (center[0] + 5, center[1] - 5)
        cv.putText(annotated, label, org, cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv.LINE_AA)
        cv.putText(annotated, label, org, cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)
    cv.putText(annotated, f"{len(objects)} objects", (10, annotated.shape[0] - 10),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv.LINE_AA)

    cvutil.save(f"task4_{name}_binary.png", binary)
    cvutil.show("Objects", annotated, f"task4_{name}_objects.png", args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
