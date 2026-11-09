// Task 3.1: line detection with the standard and the probabilistic Hough transform.
// https://docs.opencv.org/4.8.0/d9/db0/tutorial_hough_lines.html
#include "common.hpp"

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "sudoku.png");

    // Loads an image
    cv::Mat src = ex2::load(args.image, cv::IMREAD_GRAYSCALE);

    // Edge detection
    cv::Mat dst, cdst, cdstP;
    cv::Canny(src, dst, 50, 200, 3);

    // Copy edges to the images that will display the results in BGR
    cv::cvtColor(dst, cdst, cv::COLOR_GRAY2BGR);
    cdstP = cdst.clone();

    // Standard Hough Line Transform
    std::vector<cv::Vec2f> lines;  // will hold the results of the detection
    cv::HoughLines(dst, lines, 1, CV_PI / 180, 150, 0, 0);
    // Draw the lines
    for (size_t i = 0; i < lines.size(); i++) {
        float rho = lines[i][0], theta = lines[i][1];
        cv::Point pt1, pt2;
        double a = cos(theta), b = sin(theta);
        double x0 = a * rho, y0 = b * rho;
        pt1.x = cvRound(x0 + 1000 * (-b));
        pt1.y = cvRound(y0 + 1000 * (a));
        pt2.x = cvRound(x0 - 1000 * (-b));
        pt2.y = cvRound(y0 - 1000 * (a));
        cv::line(cdst, pt1, pt2, cv::Scalar(0, 0, 255), 3, cv::LINE_AA);
    }

    // Probabilistic Line Transform
    std::vector<cv::Vec4i> linesP;  // will hold the results of the detection
    cv::HoughLinesP(dst, linesP, 1, CV_PI / 180, 50, 50, 10);
    // Draw the lines
    for (size_t i = 0; i < linesP.size(); i++) {
        cv::Vec4i l = linesP[i];
        cv::line(cdstP, cv::Point(l[0], l[1]), cv::Point(l[2], l[3]), cv::Scalar(0, 0, 255), 3, cv::LINE_AA);
    }

    std::cout << "HoughLines: " << lines.size() << " lines, HoughLinesP: " << linesP.size() << " segments\n";

    ex2::show("Source", src, "task3_1_source.png", args.headless);
    ex2::show("Detected Lines (in red) - Standard Hough Line Transform", cdst, "task3_1_hough_lines.png", args.headless);
    ex2::show("Detected Lines (in red) - Probabilistic Line Transform", cdstP, "task3_1_hough_lines_p.png", args.headless);
    if (!args.headless) cv::waitKey();
    return 0;
}
