// Task 2.2: bounding rectangles and enclosing circles of contours.
// https://docs.opencv.org/4.8.0/da/d0c/tutorial_bounding_rects_circles.html
#include "common.hpp"

namespace {

cv::Mat src_gray;
int thresh = 100;
cv::RNG rng(12345);

cv::Mat boundingShapes(int threshold, size_t* count) {
    cv::Mat canny_output;
    cv::Canny(src_gray, canny_output, threshold, threshold * 2);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(canny_output, contours, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

    // Approximate contours to polygons + get bounding rects and circles
    std::vector<std::vector<cv::Point>> contours_poly(contours.size());
    std::vector<cv::Rect> boundRect(contours.size());
    std::vector<cv::Point2f> centers(contours.size());
    std::vector<float> radius(contours.size());
    for (size_t i = 0; i < contours.size(); i++) {
        cv::approxPolyDP(contours[i], contours_poly[i], 3, true);
        boundRect[i] = cv::boundingRect(contours_poly[i]);
        cv::minEnclosingCircle(contours_poly[i], centers[i], radius[i]);
    }

    // Draw polygonal contour + bounding rects + circles
    cv::Mat drawing = cv::Mat::zeros(canny_output.size(), CV_8UC3);
    for (size_t i = 0; i < contours.size(); i++) {
        cv::Scalar color = cv::Scalar(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
        cv::drawContours(drawing, contours_poly, (int)i, color);
        cv::rectangle(drawing, boundRect[i].tl(), boundRect[i].br(), color, 2);
        cv::circle(drawing, centers[i], (int)radius[i], color, 2);
    }
    if (count) *count = contours.size();
    return drawing;
}

void thresh_callback(int, void*) { cv::imshow("Contours", boundingShapes(thresh, nullptr)); }

}  // namespace

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "stuff.jpg");
    thresh = args.getInt("thresh", 100);

    cv::Mat src = ex2::load(args.image);
    // Convert image to gray and blur it
    cv::cvtColor(src, src_gray, cv::COLOR_BGR2GRAY);
    cv::blur(src_gray, src_gray, cv::Size(3, 3));
    const char* source_window = "Source";
    ex2::show(source_window, src, "task2_2_source.png", args.headless);

    size_t n = 0;
    cv::Mat drawing = boundingShapes(thresh, &n);
    std::cout << "Canny threshold " << thresh << ": " << n << " contours\n";
    ex2::show("Contours", drawing, "task2_2_bounding_rects_circles.png", args.headless);
    if (args.headless) return 0;

    const int max_thresh = 255;
    cv::createTrackbar("Canny thresh:", source_window, &thresh, max_thresh, thresh_callback);
    cv::waitKey();
    return 0;
}
