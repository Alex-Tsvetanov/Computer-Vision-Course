// Task 4: edge detection with the Laplace operator.
// https://docs.opencv.org/4.8.0/d5/db5/tutorial_laplace_operator.html
#include "common.hpp"

int main(int argc, char** argv) {
    ex1::Args args(argc, argv, "lena.jpg");
    const int kernel_size = 3, scale = 1, delta = 0, ddepth = CV_16S;
    const std::string window = "Laplace Demo";

    cv::Mat src = ex1::load(args.image), src_gray, dst, abs_dst;
    cv::GaussianBlur(src, src, cv::Size(3, 3), 0, 0, cv::BORDER_DEFAULT);
    cv::cvtColor(src, src_gray, cv::COLOR_BGR2GRAY);

    cv::Laplacian(src_gray, dst, ddepth, kernel_size, scale, delta, cv::BORDER_DEFAULT);
    cv::convertScaleAbs(dst, abs_dst);

    ex1::show(window, abs_dst, "task4_laplace.png", args.headless);
    if (!args.headless) cv::waitKey(0);
    return 0;
}
