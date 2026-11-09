// Task 3.2: circle detection with the Hough transform.
// https://docs.opencv.org/4.8.0/d4/d70/tutorial_hough_circle.html
#include "common.hpp"

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "smarties.png");

    // Loads an image
    cv::Mat src = ex2::load(args.image, cv::IMREAD_COLOR);

    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::medianBlur(gray, gray, 5);

    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(gray, circles, cv::HOUGH_GRADIENT, 1,
                     gray.rows / 16,  // change this value to detect circles with different distances to each other
                     100, 30, 1, 30   // change the last two parameters (min_radius & max_radius) to detect larger circles
    );

    for (size_t i = 0; i < circles.size(); i++) {
        cv::Vec3i c = circles[i];
        cv::Point center = cv::Point(c[0], c[1]);
        // circle center
        cv::circle(src, center, 1, cv::Scalar(0, 100, 100), 3, cv::LINE_AA);
        // circle outline
        int radius = c[2];
        cv::circle(src, center, radius, cv::Scalar(255, 0, 255), 3, cv::LINE_AA);
    }

    std::cout << "HoughCircles: " << circles.size() << " circles\n";
    ex2::show("detected circles", src, "task3_2_hough_circles.png", args.headless);
    if (!args.headless) cv::waitKey();
    return 0;
}
