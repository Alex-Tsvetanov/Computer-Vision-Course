// Task 2.4: area and perimeter of contours (image moments).
// https://docs.opencv.org/4.8.0/d0/d49/tutorial_moments.html
#include <cstdio>
#include <fstream>

#include "common.hpp"

namespace {

cv::Mat src_gray;
int thresh = 100;
cv::RNG rng(12345);

struct Row {
    int i;
    double m00, area, length;
};

cv::Mat moments(int threshold, std::vector<Row>& rows) {
    // Detect edges using Canny
    cv::Mat canny_output;
    cv::Canny(src_gray, canny_output, threshold, threshold * 2, 3);

    // Find contours
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(canny_output, contours, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

    // Get the moments
    std::vector<cv::Moments> mu(contours.size());
    for (size_t i = 0; i < contours.size(); i++) mu[i] = cv::moments(contours[i]);

    // Get the mass centers (add 1e-5 to avoid division by zero)
    std::vector<cv::Point2f> mc(contours.size());
    for (size_t i = 0; i < contours.size(); i++)
        mc[i] = cv::Point2f(static_cast<float>(mu[i].m10 / (mu[i].m00 + 1e-5)),
                            static_cast<float>(mu[i].m01 / (mu[i].m00 + 1e-5)));

    // Draw contours
    cv::Mat drawing = cv::Mat::zeros(canny_output.size(), CV_8UC3);
    for (size_t i = 0; i < contours.size(); i++) {
        cv::Scalar color = cv::Scalar(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
        cv::drawContours(drawing, contours, (int)i, color, 2);
        cv::circle(drawing, mc[i], 4, color, -1);
    }

    // Calculate the area with the moments 00 and compare with the result of the OpenCV function
    rows.clear();
    for (size_t i = 0; i < contours.size(); i++) {
        Row r{(int)i, mu[i].m00, cv::contourArea(contours[i]), cv::arcLength(contours[i], true)};
        rows.push_back(r);
        std::printf(" * Contour[%d] - Area (M_00) = %.2f - Area OpenCV: %.2f - Length: %.2f\n", r.i, r.m00, r.area,
                    r.length);
    }
    return drawing;
}

void thresh_callback(int, void*) {
    std::vector<Row> rows;
    cv::imshow("Contours", moments(thresh, rows));
}

}  // namespace

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "stuff.jpg");
    thresh = args.getInt("thresh", 100);

    cv::Mat src = ex2::load(args.image);
    // Convert image to gray and blur it
    cv::cvtColor(src, src_gray, cv::COLOR_BGR2GRAY);
    cv::blur(src_gray, src_gray, cv::Size(3, 3));
    const char* source_window = "Source";
    ex2::show(source_window, src, "task2_4_source.png", args.headless);

    std::vector<Row> rows;
    cv::Mat drawing = moments(thresh, rows);
    std::ofstream csv(ex2::savePath("task2_4_moments.csv"));
    csv << "contour,area_m00,area_contourArea,length\n";
    char line[128];
    for (const Row& r : rows) {
        std::snprintf(line, sizeof line, "%d,%.2f,%.2f,%.2f\n", r.i, r.m00, r.area, r.length);
        csv << line;
    }
    std::cout << "saved output/task2_4_moments.csv\n";
    ex2::show("Contours", drawing, "task2_4_moments.png", args.headless);
    if (args.headless) return 0;

    const int max_thresh = 255;
    cv::createTrackbar("Canny thresh:", source_window, &thresh, max_thresh, thresh_callback);
    cv::waitKey();
    return 0;
}
