"""Task 1: load, display and save an image.

Python port of https://docs.opencv.org/4.8.0/db/deb/tutorial_display_image.html
(the JS tutorial d24/tutorial_js_image_display does the same with imread/imshow on a canvas).
"""
import cv2 as cv

import cvutil


def main():
    args = cvutil.parser(__doc__, "starry_night.jpg").parse_args()

    img = cvutil.load(args.image)
    print(f"loaded {args.image}: {img.shape[1]}x{img.shape[0]}, {img.shape[2]} channels, dtype {img.dtype}")

    if args.headless:
        cvutil.save("task1_starry_night.png", img)
        return

    cv.imshow("Display window", img)
    print("Press 's' to save the image as output/task1_starry_night.png, any other key to exit")
    k = cv.waitKey(0)
    if k == ord("s"):
        cvutil.save("task1_starry_night.png", img)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
