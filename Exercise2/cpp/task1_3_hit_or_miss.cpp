// Task 1.3: the Hit-or-Miss transform.
// https://docs.opencv.org/4.8.0/db/d06/tutorial_hitOrMiss.html
// Kernel values: 1 = must be foreground, -1 = must be background, 0 = don't care.
// This kernel finds background pixels whose 4 neighbours (up, down, left, right) are all foreground.
#include "common.hpp"

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "");  // the input is built in code, no image is loaded

    cv::Mat input_image = (cv::Mat_<uchar>(8, 8) <<
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 255, 255, 255, 0, 0, 0, 255,
        0, 255, 255, 255, 0, 0, 0, 0,
        0, 255, 255, 255, 0, 255, 0, 0,
        0, 0, 255, 0, 0, 0, 0, 0,
        0, 0, 255, 0, 0, 255, 255, 0,
        0, 255, 0, 255, 0, 0, 255, 0,
        0, 255, 255, 255, 0, 0, 0, 0);

    cv::Mat kernel = (cv::Mat_<int>(3, 3) <<
        0, 1, 0,
        1, -1, 1,
        0, 1, 0);

    cv::Mat output_image;
    cv::morphologyEx(input_image, output_image, cv::MORPH_HITMISS, kernel);

    std::vector<cv::Point> hits;
    cv::findNonZero(output_image, hits);
    std::cout << "Hit-or-Miss matches (x, y): [";
    for (size_t i = 0; i < hits.size(); ++i) std::cout << (i ? ", " : "") << "(" << hits[i].x << ", " << hits[i].y << ")";
    std::cout << "]\n";

    const int rate = 50;
    kernel = (kernel + 1) * 127;
    kernel.convertTo(kernel, CV_8U);

    cv::resize(kernel, kernel, cv::Size(), rate, rate, cv::INTER_NEAREST);
    cv::resize(input_image, input_image, cv::Size(), rate, rate, cv::INTER_NEAREST);
    cv::resize(output_image, output_image, cv::Size(), rate, rate, cv::INTER_NEAREST);

    ex2::show("kernel", kernel, "task1_3_kernel.png", args.headless);
    ex2::show("Original", input_image, "task1_3_input.png", args.headless);
    ex2::show("Hit or Miss", output_image, "task1_3_hit_or_miss.png", args.headless);
    if (!args.headless) {
        cv::moveWindow("kernel", 0, 0);
        cv::moveWindow("Original", 0, 200);
        cv::moveWindow("Hit or Miss", 500, 200);
        cv::waitKey(0);
    }
    return 0;
}
