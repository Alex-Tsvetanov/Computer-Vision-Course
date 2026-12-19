// Task 1.3: principal component analysis (PCA) to find the orientation of objects.
//
// https://docs.opencv.org/4.8.0/d1/dee/tutorial_introduction_to_pca.html
// Every contour between 100 and 100000 px^2 is treated as a 2-D point set; its mean is the object's center,
// the first eigenvector (green, length ~ eigenvalue) its main direction and the second one (cyan) the
// perpendicular direction. The label shows the rotation angle the same way as the Python tutorial.
#include <cmath>
#include <cstdio>

#include "common.hpp"

namespace {

void drawAxis(cv::Mat& img, cv::Point2d p, cv::Point2d q, cv::Scalar colour, const double scale = 0.2) {
    double angle = std::atan2(p.y - q.y, p.x - q.x);  // angle in radians
    double hypotenuse = std::sqrt((p.y - q.y) * (p.y - q.y) + (p.x - q.x) * (p.x - q.x));

    // Here we lengthen the arrow by a factor of scale
    q.x = p.x - scale * hypotenuse * std::cos(angle);
    q.y = p.y - scale * hypotenuse * std::sin(angle);
    // (the C++ tutorial passes cv::Point (rounds); truncate like the Python tutorial's int() instead)
    auto pt = [](cv::Point2d a) { return cv::Point(static_cast<int>(a.x), static_cast<int>(a.y)); };
    cv::line(img, pt(p), pt(q), colour, 1, cv::LINE_AA);

    // create the arrow hooks
    p.x = q.x + 9 * std::cos(angle + CV_PI / 4);
    p.y = q.y + 9 * std::sin(angle + CV_PI / 4);
    cv::line(img, pt(p), pt(q), colour, 1, cv::LINE_AA);

    p.x = q.x + 9 * std::cos(angle - CV_PI / 4);
    p.y = q.y + 9 * std::sin(angle - CV_PI / 4);
    cv::line(img, pt(p), pt(q), colour, 1, cv::LINE_AA);
}

double getOrientation(const std::vector<cv::Point>& pts, cv::Mat& img, cv::Point& cntr, cv::Vec2d& eigen_val) {
    // Construct a buffer used by the pca analysis
    int sz = static_cast<int>(pts.size());
    cv::Mat data_pts(sz, 2, CV_64F);
    for (int i = 0; i < data_pts.rows; i++) {
        data_pts.at<double>(i, 0) = pts[i].x;
        data_pts.at<double>(i, 1) = pts[i].y;
    }

    // Perform PCA analysis
    cv::PCA pca_analysis(data_pts, cv::Mat(), cv::PCA::DATA_AS_ROW);

    // Store the center of the object
    cntr = cv::Point(static_cast<int>(pca_analysis.mean.at<double>(0, 0)),
                     static_cast<int>(pca_analysis.mean.at<double>(0, 1)));

    // Store the eigenvalues and eigenvectors
    std::vector<cv::Point2d> eigen_vecs(2);
    for (int i = 0; i < 2; i++) {
        eigen_vecs[i] = cv::Point2d(pca_analysis.eigenvectors.at<double>(i, 0), pca_analysis.eigenvectors.at<double>(i, 1));
        eigen_val[i] = pca_analysis.eigenvalues.at<double>(i);
    }

    // Draw the principal components
    cv::circle(img, cntr, 3, cv::Scalar(255, 0, 255), 2);
    cv::Point2d c(cntr.x, cntr.y);
    cv::Point2d p1 = c + 0.02 * eigen_vecs[0] * eigen_val[0];
    cv::Point2d p2 = c - 0.02 * eigen_vecs[1] * eigen_val[1];
    drawAxis(img, c, p1, cv::Scalar(0, 255, 0), 1);
    drawAxis(img, c, p2, cv::Scalar(255, 255, 0), 5);

    double angle = std::atan2(eigen_vecs[0].y, eigen_vecs[0].x);  // orientation in radians

    // Label with the rotation angle (as in the Python tutorial)
    std::string label = "  Rotation Angle: " + std::to_string(-static_cast<int>(angle * 180 / CV_PI) - 90) + " degrees";
    cv::rectangle(img, cv::Point(cntr.x, cntr.y - 25), cv::Point(cntr.x + 250, cntr.y + 10), cv::Scalar(255, 255, 255),
                  -1);
    cv::putText(img, label, cntr, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    return angle;
}

}  // namespace

int main(int argc, char** argv) {
    ex5::Args args(argc, argv, "pca_test1.jpg");

    // Load image
    cv::Mat src = ex5::load(args.image);
    ex5::show("src", src, "task1_3_src.png", args.headless);

    // Convert image to grayscale
    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    // Convert image to binary
    cv::Mat bw;
    cv::threshold(gray, bw, 50, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    ex5::save("task1_3_binary.png", bw);

    // Find all the contours in the thresholded image
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bw, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);

    std::printf("%7s %5s %5s %7s %6s %9s %9s\n", "contour", "cx", "cy", "angle", "label", "lambda1", "lambda2");
    int n = 0;
    for (size_t i = 0; i < contours.size(); i++) {
        // Calculate the area of each contour
        double area = cv::contourArea(contours[i]);
        // Ignore contours that are too small or too large
        if (area < 1e2 || 1e5 < area) continue;

        // Draw each contour only for visualisation purposes
        cv::drawContours(src, contours, static_cast<int>(i), cv::Scalar(0, 0, 255), 2);
        // Find the orientation of each shape
        cv::Point cntr;
        cv::Vec2d ev;
        double angle = getOrientation(contours[i], src, cntr, ev);
        double deg = angle * 180 / CV_PI;
        ++n;
        std::printf("%7zu %5d %5d %7.1f %6d %9.1f %9.1f\n", i, cntr.x, cntr.y, deg, -static_cast<int>(deg) - 90, ev[0],
                    ev[1]);
    }
    std::printf("%d objects\n", n);

    ex5::show("output", src, "task1_3_pca.png", args.headless);
    if (!args.headless) cv::waitKey(0);
    return 0;
}
