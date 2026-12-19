"""Task 2.1: face and eye detection with Haar cascades.

Python port of https://docs.opencv.org/4.8.0/db/d28/tutorial_cascade_classifier.html
Gray + equalizeHist, faces with haarcascade_frontalface_alt (magenta ellipses), then eyes inside every
face with haarcascade_eye_tree_eyeglasses (blue circles). Works on an image, a video or a camera.

Examples:
    python task2_1_face_eye_detection.py                              # lena.jpg
    python task2_1_face_eye_detection.py solvay_conference_1927.jpg
    python task2_1_face_eye_detection.py --camera 0                   # live, as in the tutorial
"""
import argparse

import cv2 as cv

import faces


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    faces.add_source_arguments(p, "lena.jpg")
    p.add_argument("--face_cascade", default=faces.FACE_CASCADE, help="path to the face cascade")
    p.add_argument("--eyes_cascade", default=faces.EYES_CASCADE, help="path to the eyes cascade")
    args = p.parse_args()

    face_cascade = faces.load_cascade(args.face_cascade)
    eyes_cascade = faces.load_cascade(args.eyes_cascade)

    def detect_and_display(frame):
        frame = frame.copy()
        frame_gray = faces.prepare(frame)
        # -- Detect faces
        found = face_cascade.detectMultiScale(frame_gray)
        n_eyes = 0
        for (x, y, w, h) in found:
            center = (x + w // 2, y + h // 2)
            frame = cv.ellipse(frame, center, (w // 2, h // 2), 0, 0, 360, (255, 0, 255), 4)
            face_roi = frame_gray[y:y + h, x:x + w]
            # -- In each face, detect eyes
            eyes = eyes_cascade.detectMultiScale(face_roi)
            n_eyes += len(eyes)
            for (x2, y2, w2, h2) in eyes:
                eye_center = (x + x2 + w2 // 2, y + y2 + h2 // 2)
                radius = int(round((w2 + h2) * 0.25))
                frame = cv.circle(frame, eye_center, radius, (255, 0, 0), 4)
        return frame, {"faces": frame}, f"{len(found)} faces, {n_eyes} eyes"

    faces.run(args, detect_and_display, "task2_1")


if __name__ == "__main__":
    main()
