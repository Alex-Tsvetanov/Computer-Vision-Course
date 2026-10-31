// Task 3: edge detection with the Sobel operator.
// https://docs.opencv.org/4.8.0/d2/d2c/tutorial_sobel_derivatives.html
// plus the CV_8U vs CV_64F comparison from https://docs.opencv.org/4.8.0/da/d85/tutorial_js_gradients.html
#include "common.hpp"

int main(int argc, char** argv) {
    ex1::Args args(argc, argv, "lena.jpg");
    const int ksize = args.getInt("ksize", 3);  // -1 = Scharr
    const int scale = args.getInt("scale", 1);
    const int delta = args.getInt("delta", 0);
    const int ddepth = CV_16S;
    const std::string window = "Sobel Demo - Simple Edge Detector";

    cv::Mat src = ex1::load(args.image), gray;
    cv::GaussianBlur(src, src, cv::Size(3, 3), 0, 0, cv::BORDER_DEFAULT);
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    cv::Mat grad_x, grad_y, abs_grad_x, abs_grad_y, grad;
    cv::Sobel(gray, grad_x, ddepth, 1, 0, ksize, scale, delta, cv::BORDER_DEFAULT);
    cv::Sobel(gray, grad_y, ddepth, 0, 1, ksize, scale, delta, cv::BORDER_DEFAULT);
    cv::convertScaleAbs(grad_x, abs_grad_x);
    cv::convertScaleAbs(grad_y, abs_grad_y);
    cv::addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0, grad);

    ex1::save("task3_sobel_x.png", abs_grad_x);
    ex1::save("task3_sobel_y.png", abs_grad_y);
    ex1::show(window, grad, "task3_sobel.png", args.headless);

    // JS tutorial: why the output depth matters. With CV_8U the negative
    // (white-to-black) slopes are clipped to 0 and those edges disappear.
    cv::Mat box = cv::Mat::zeros(200, 200, CV_8U), sobel8u, sobel64f, abs64f, row;
    cv::rectangle(box, cv::Point(60, 60), cv::Point(140, 140), cv::Scalar(255), cv::FILLED);
    cv::Sobel(box, sobel8u, CV_8U, 1, 0, 5);
    cv::Sobel(box, sobel64f, CV_64F, 1, 0, 5);
    cv::convertScaleAbs(sobel64f, abs64f);
    cv::hconcat(std::vector<cv::Mat>{box, sobel8u, abs64f}, row);
    ex1::save("task3_depth_cv8u_vs_cv64f.png", row);

    if (!args.headless) cv::waitKey(0);
    return 0;
}
