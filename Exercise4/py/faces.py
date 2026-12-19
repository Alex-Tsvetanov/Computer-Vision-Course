"""Face detection helpers shared by tasks 2.1 and 2.2: cascades and image / video / camera input."""
import os

import cv2 as cv

import cvutil

FACE_CASCADE = "haarcascade_frontalface_alt.xml"
EYES_CASCADE = "haarcascade_eye_tree_eyeglasses.xml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_cascade(name):
    """The cascade from data/ (or a given path); falls back to the copy installed with opencv-python."""
    cascade = cv.CascadeClassifier()
    for path in (cvutil.data_path(name), os.path.join(cv.data.haarcascades, os.path.basename(name))):
        if os.path.exists(path) and cascade.load(path):
            return cascade
    raise SystemExit(f"--(!)Error loading cascade: {name}")


def prepare(frame):
    """Gray, histogram-equalized frame, as the detector expects it."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    return cv.equalizeHist(gray)


def add_source_arguments(p, default_image):
    p.add_argument("input", nargs="?", default=default_image,
                   help=f"image or video file (default ../data/{default_image})")
    p.add_argument("--camera", type=int, default=None, help="use this camera device instead of a file")
    p.add_argument("--max-frames", type=int, default=0, help="stop a video after this many frames (0 = all)")
    p.add_argument("--headless", action="store_true", help="do not open windows, only save results to output/")


def run(args, process, prefix):
    """Calls process(frame) -> (shown image, {suffix: image to save}, summary) on an image, video or camera.

    An image is processed once and every returned image is saved as output/<prefix>_<name>_<suffix>.png.
    For a video or camera the shown image of each frame is written to output/<prefix>_<name>.avi and,
    unless --headless, displayed until Esc or q.
    """
    is_image = args.camera is None and os.path.splitext(args.input)[1].lower() in IMAGE_EXTENSIONS
    if is_image:
        name = cvutil.stem(args.input)
        shown, saved, summary = process(cvutil.load(args.input))
        print(f"{name}: {summary}")
        for suffix, img in saved.items():
            cvutil.save(f"{prefix}_{name}_{suffix}.png", img)
        if not args.headless:
            cv.imshow("Capture - Face detection", shown)
            cv.waitKey()
            cv.destroyAllWindows()
        return

    if args.camera is not None:
        cap, name = cv.VideoCapture(args.camera), f"camera{args.camera}"
    else:
        cap, name = cv.VideoCapture(cvutil.data_path(args.input)), cvutil.stem(args.input)
    if not cap.isOpened():
        raise SystemExit("--(!)Error opening video capture")
    fps = cap.get(cv.CAP_PROP_FPS) or 25
    writer, frames = None, 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        shown, _, summary = process(frame)
        if frames == 0:
            print(f"{name}, first frame: {summary}")
        if writer is None:
            path = cvutil.save_path(f"{prefix}_{name}.avi")
            writer = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"MJPG"), fps, (shown.shape[1], shown.shape[0]))
        writer.write(shown)
        frames += 1
        if not args.headless:
            cv.imshow("Capture - Face detection", shown)
            if cv.waitKey(10) in (27, ord("q")):
                break
        if args.max_frames and frames >= args.max_frames:
            break
    if writer is not None:
        writer.release()
        print(f"{name}: {frames} frames, saved output/{prefix}_{name}.avi")
    cv.destroyAllWindows()
