// Task 2.1: face and eye detection with Haar cascades.
//
// https://docs.opencv.org/4.8.0/db/d28/tutorial_cascade_classifier.html
// Gray + equalizeHist, faces with haarcascade_frontalface_alt (magenta ellipses), then eyes inside every
// face with haarcascade_eye_tree_eyeglasses (blue circles). Works on an image, a video or a camera.
//
// Usage (same as task2_1_face_eye_detection.py):
//   task2_1_face_eye_detection                               lena.jpg
//   task2_1_face_eye_detection solvay_conference_1927.jpg
//   task2_1_face_eye_detection --camera 0                    live, as in the tutorial
// Other options: --face_cascade F, --eyes_cascade F, --max-frames N, --headless
#include "faces.hpp"

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "lena.jpg");
    cv::CascadeClassifier face_cascade = ex4::loadCascade(args.get("face_cascade", ex4::kFaceCascade));
    cv::CascadeClassifier eyes_cascade = ex4::loadCascade(args.get("eyes_cascade", ex4::kEyesCascade));

    auto detectAndDisplay = [&](const cv::Mat& input) {
        cv::Mat frame = input.clone();
        cv::Mat frame_gray = ex4::prepare(frame);
        //-- Detect faces
        std::vector<cv::Rect> faces;
        face_cascade.detectMultiScale(frame_gray, faces);
        size_t n_eyes = 0;
        for (size_t i = 0; i < faces.size(); i++) {
            cv::Point center(faces[i].x + faces[i].width / 2, faces[i].y + faces[i].height / 2);
            cv::ellipse(frame, center, cv::Size(faces[i].width / 2, faces[i].height / 2), 0, 0, 360,
                        cv::Scalar(255, 0, 255), 4);
            cv::Mat faceROI = frame_gray(faces[i]);
            //-- In each face, detect eyes
            std::vector<cv::Rect> eyes;
            eyes_cascade.detectMultiScale(faceROI, eyes);
            n_eyes += eyes.size();
            for (size_t j = 0; j < eyes.size(); j++) {
                cv::Point eye_center(faces[i].x + eyes[j].x + eyes[j].width / 2,
                                     faces[i].y + eyes[j].y + eyes[j].height / 2);
                int radius = cvRound((eyes[j].width + eyes[j].height) * 0.25);
                cv::circle(frame, eye_center, radius, cv::Scalar(255, 0, 0), 4);
            }
        }
        ex4::Processed p;
        p.shown = frame;
        p.saved = {{"faces", frame}};
        p.summary = std::to_string(faces.size()) + " faces, " + std::to_string(n_eyes) + " eyes";
        return p;
    };
    return ex4::run(args, detectAndDisplay, "task2_1");
}
