// Task 2: smoothing filters - homogeneous (box), Gaussian, median and bilateral.
// https://docs.opencv.org/4.8.0/dc/dd3/tutorial_gausian_median_blur_bilateral_filter.html
// plus the filter2D example from https://docs.opencv.org/4.8.0/dd/d6a/tutorial_js_filtering.html
#include <algorithm>
#include <functional>

#include "common.hpp"

namespace {

const int DELAY_CAPTION = 1500;
const int DELAY_BLUR = 100;
const int MAX_KERNEL_LENGTH = 31;
const char* WINDOW = "Smoothing Demo";

cv::Mat caption(const cv::Mat& src, const std::string& text) {
    cv::Mat dst = cv::Mat::zeros(src.size(), src.type());
    cv::putText(dst, text, cv::Point(src.cols / 4, src.rows / 2), cv::FONT_HERSHEY_COMPLEX, 1,
                cv::Scalar(255, 255, 255));
    return dst;
}

std::string slug(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return c == ' ' ? '_' : std::tolower(c); });
    return s;
}

// Apply a filter with growing kernel size, as the tutorial does, and save a few steps.
bool runFilter(const std::string& name, const cv::Mat& src,
               const std::function<void(const cv::Mat&, cv::Mat&, int)>& apply, bool headless) {
    if (!headless) {
        cv::imshow(WINDOW, caption(src, name));
        if (cv::waitKey(DELAY_CAPTION) >= 0) return false;
    }
    cv::Mat dst;
    for (int i = 1; i < MAX_KERNEL_LENGTH; i += 2) {
        apply(src, dst, i);
        if (i == 5 || i == 15 || i == MAX_KERNEL_LENGTH - 2)
            ex1::save("task2_" + slug(name) + "_k" + std::to_string(i) + ".png", dst);
        if (!headless) {
            cv::imshow(WINDOW, dst);
            if (cv::waitKey(DELAY_BLUR) >= 0) return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    ex1::Args args(argc, argv, "lena.jpg");
    cv::Mat src = ex1::load(args.image);
    ex1::save("task2_original.png", src);

    // JS tutorial: 2D convolution with a normalized 5x5 averaging kernel
    cv::Mat kernel = cv::Mat::ones(5, 5, CV_32F) / 25.0f, conv;
    cv::filter2D(src, conv, -1, kernel);
    ex1::save("task2_filter2d_k5.png", conv);

    using F = std::function<void(const cv::Mat&, cv::Mat&, int)>;
    const std::vector<std::pair<std::string, F>> filters = {
        {"Homogeneous Blur", [](const cv::Mat& s, cv::Mat& d, int i) { cv::blur(s, d, cv::Size(i, i), cv::Point(-1, -1)); }},
        {"Gaussian Blur", [](const cv::Mat& s, cv::Mat& d, int i) { cv::GaussianBlur(s, d, cv::Size(i, i), 0, 0); }},
        {"Median Blur", [](const cv::Mat& s, cv::Mat& d, int i) { cv::medianBlur(s, d, i); }},
        {"Bilateral Blur", [](const cv::Mat& s, cv::Mat& d, int i) { cv::bilateralFilter(s, d, i, i * 2, i / 2.0); }},
    };
    for (const auto& [name, apply] : filters)
        if (!runFilter(name, src, apply, args.headless)) break;

    if (!args.headless) {
        cv::imshow(WINDOW, caption(src, "Done!"));
        cv::waitKey(DELAY_CAPTION);
    }
    return 0;
}
