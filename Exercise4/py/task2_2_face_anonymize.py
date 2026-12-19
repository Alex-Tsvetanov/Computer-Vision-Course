"""Task 2.2 (independent): find the faces in an image or video and anonymize them.

    input -> gray + equalizeHist -> Haar cascade faces -> enlarge each box by --padding
          -> filter only the face region (rectangle or ellipse) -> output

Methods (--method):
    gaussian         GaussianBlur of the face region, kernel --ksize (0 = about 1/2 of the face width)
    median           medianBlur of the face region, same kernel size
    pixelate         the region is split into --blocks x --blocks sub-blocks and every block is
                     replaced by its own mean colour (each block is smoothed separately)
    pixelate_blur    pixelate, then a Gaussian blur with a kernel of about one block, which hides the
                     block edges (a smooth mosaic)

For an image it saves the anonymized image and a side-by-side comparison (detections on the left,
result on the right). For a video or a camera (--camera N) the anonymized frames are shown live
and written to output/ as an AVI.

Examples:
    python task2_2_face_anonymize.py                                     # solvay_conference_1927.jpg, pixelate
    python task2_2_face_anonymize.py --method gaussian --shape ellipse
    python task2_2_face_anonymize.py --method pixelate --blocks 5
    python task2_2_face_anonymize.py --camera 0 --method pixelate_blur   # live
"""
import argparse

import numpy as np
import cv2 as cv

import cvutil
import faces

METHODS = ["gaussian", "median", "pixelate", "pixelate_blur"]


def odd(n):
    n = max(int(n), 3)
    return n if n % 2 == 1 else n + 1


def pixelate(roi, blocks):
    """Replace every one of the blocks x blocks sub-blocks by its mean colour."""
    out = roi.copy()
    h, w = roi.shape[:2]
    ys = [h * i // blocks for i in range(blocks + 1)]
    xs = [w * j // blocks for j in range(blocks + 1)]
    for i in range(blocks):
        for j in range(blocks):
            block = out[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if block.size:
                block[:] = np.floor(np.array(cv.mean(block)[:3]) + 0.5).astype(np.uint8)  # round half up
    return out


def anonymize_roi(roi, method, blocks, ksize):
    h, w = roi.shape[:2]
    k = odd(ksize if ksize > 0 else w // 2)
    if method == "gaussian":
        return cv.GaussianBlur(roi, (k, k), 0)
    if method == "median":
        return cv.medianBlur(roi, k)
    if method == "pixelate":
        return pixelate(roi, blocks)
    if method == "pixelate_blur":
        return cv.GaussianBlur(pixelate(roi, blocks), (odd(w // blocks), odd(h // blocks)), 0)
    raise ValueError(method)


def face_boxes(gray, cascade, args):
    found = cascade.detectMultiScale(gray, scaleFactor=args.scale_factor, minNeighbors=args.min_neighbors,
                                     minSize=(args.min_size, args.min_size))
    boxes = []
    H, W = gray.shape
    for (x, y, w, h) in found:
        # enlarge the box: the cascade's square covers eyes to mouth, not the forehead and chin
        px, py = int(round(w * args.padding)), int(round(h * args.padding))
        x0, y0 = max(x - px, 0), max(y - py, 0)
        x1, y1 = min(x + w + px, W), min(y + h + py, H)
        boxes.append((x0, y0, x1 - x0, y1 - y0))
    boxes.sort(key=lambda b: (b[0], b[1]))  # left to right, so the numbering is stable
    return boxes


def anonymize(frame, boxes, args):
    out = frame.copy()
    for (x, y, w, h) in boxes:
        roi = out[y:y + h, x:x + w]
        filtered = anonymize_roi(roi, args.method, args.blocks, args.ksize)
        if args.shape == "ellipse":
            mask = np.zeros((h, w), np.uint8)
            cv.ellipse(mask, (w // 2, h // 2), (w // 2, h // 2), 0, 0, 360, 255, cv.FILLED)
            filtered = np.where(mask[:, :, None] > 0, filtered, roi)
        out[y:y + h, x:x + w] = filtered
    return out


def annotate(frame, boxes):
    img = frame.copy()
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv.putText(img, str(i), (x + 2, y - 4), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv.LINE_AA)
    return img


def label(img, text):
    scale = max(img.shape[1] / 1000, 0.6)  # readable on small and large images
    org = (10, int(round(35 * scale)))
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), int(round(5 * scale)), cv.LINE_AA)
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), int(round(2 * scale)), cv.LINE_AA)
    return img


def method_tag(args):
    tag = args.method + (f"{args.blocks}" if args.method.startswith("pixelate") else "")
    return tag + ("_ellipse" if args.shape == "ellipse" else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    faces.add_source_arguments(p, "solvay_conference_1927.jpg")
    p.add_argument("--method", choices=METHODS, default="pixelate", help="smoothing method (default pixelate)")
    p.add_argument("--blocks", type=int, default=8, help="sub-blocks per side for pixelate (default 8)")
    p.add_argument("--ksize", type=int, default=0, help="kernel size for gaussian/median, 0 = auto (default)")
    p.add_argument("--shape", choices=["rect", "ellipse"], default="rect", help="region to filter (default rect)")
    p.add_argument("--padding", type=float, default=0.1, help="enlarge each face box by this fraction (default 0.1)")
    p.add_argument("--scale-factor", type=float, default=1.1, help="detectMultiScale scaleFactor (default 1.1)")
    p.add_argument("--min-neighbors", type=int, default=5, help="detectMultiScale minNeighbors (default 5)")
    p.add_argument("--min-size", type=int, default=20, help="smallest face in pixels (default 20)")
    p.add_argument("--cascade", default=faces.FACE_CASCADE, help="face cascade (default haarcascade_frontalface_alt)")
    args = p.parse_args()
    if args.blocks < 1:
        p.error("--blocks must be at least 1")

    cascade = faces.load_cascade(args.cascade)
    tag = method_tag(args)

    def process(frame):
        boxes = face_boxes(faces.prepare(frame), cascade, args)
        result = anonymize(frame, boxes, args)
        summary = f"{len(boxes)} faces anonymized with {tag}"
        side_by_side = cv.hconcat([label(annotate(frame, boxes), f"{len(boxes)} faces detected"),
                                   label(result.copy(), f"anonymized: {tag}")])
        return result, {tag: result, f"{tag}_side_by_side": side_by_side}, summary

    faces.run(args, process, "task2_2")


if __name__ == "__main__":
    main()
