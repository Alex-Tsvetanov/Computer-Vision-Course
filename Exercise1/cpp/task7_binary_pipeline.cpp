// Task 7 (independent): build a binary image from an input image by applying,
// in sequence, a smoothing filter, a differential operator and a threshold operation.
//
//   input -> grayscale -> filter -> differential operator -> |gradient| (8-bit) -> threshold -> binary
//
// Options (same as task7_binary_pipeline.py):
//   --filter    box | gaussian | median | bilateral   (default gaussian)
//   --ksize     odd filter kernel size                (default 5)
//   --operator  sobel | scharr | laplace              (default sobel)
//   --threshold fixed | otsu | adaptive               (default otsu)
//   --value     threshold for fixed, offset for adaptive (default 40)
#include <cstdio>

#include "common.hpp"

namespace {

[[noreturn]] void fail(const std::string& msg) {
    std::cerr << msg << "\n";
    std::exit(2);
}

cv::Mat applyFilter(const cv::Mat& img, const std::string& name, int k) {
    cv::Mat dst;
    if (name == "box") cv::blur(img, dst, cv::Size(k, k));
    else if (name == "gaussian") cv::GaussianBlur(img, dst, cv::Size(k, k), 0);
    else if (name == "median") cv::medianBlur(img, dst, k);
    else if (name == "bilateral") cv::bilateralFilter(img, dst, k, k * 2, k / 2.0);
    else fail("unknown --filter " + name);
    return dst;
}

cv::Mat magnitude(const cv::Mat& gx, const cv::Mat& gy) {
    cv::Mat ax, ay, dst;
    cv::convertScaleAbs(gx, ax);
    cv::convertScaleAbs(gy, ay);
    cv::addWeighted(ax, 0.5, ay, 0.5, 0, dst);
    return dst;
}

cv::Mat applyOperator(const cv::Mat& img, const std::string& name) {
    cv::Mat gx, gy, dst;
    if (name == "sobel") {
        cv::Sobel(img, gx, CV_16S, 1, 0, 3);
        cv::Sobel(img, gy, CV_16S, 0, 1, 3);
        return magnitude(gx, gy);
    }
    if (name == "scharr") {
        cv::Scharr(img, gx, CV_16S, 1, 0);
        cv::Scharr(img, gy, CV_16S, 0, 1);
        return magnitude(gx, gy);
    }
    if (name == "laplace") {
        cv::Laplacian(img, gx, CV_16S, 3);
        cv::convertScaleAbs(gx, dst);
        return dst;
    }
    fail("unknown --operator " + name);
}

// Returns the threshold used, or -1 for adaptive.
double applyThreshold(const cv::Mat& img, cv::Mat& dst, const std::string& method, int value) {
    if (method == "fixed") return cv::threshold(img, dst, value, 255, cv::THRESH_BINARY);
    if (method == "otsu") return cv::threshold(img, dst, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    if (method == "adaptive") {
        // an edge pixel must be noticeably stronger than its neighbourhood
        cv::adaptiveThreshold(img, dst, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, 15, -value);
        return -1;
    }
    fail("unknown --threshold " + method);
}

cv::Mat labelled(const cv::Mat& img, const std::string& text) {
    cv::Mat out;
    if (img.channels() == 1) cv::cvtColor(img, out, cv::COLOR_GRAY2BGR);
    else out = img.clone();
    cv::putText(out, text, cv::Point(8, 24), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
    cv::putText(out, text, cv::Point(8, 24), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    ex1::Args args(argc, argv, "lena.jpg");
    const std::string filter = args.get("filter", "gaussian");
    const std::string op = args.get("operator", "sobel");
    const std::string method = args.get("threshold", "otsu");
    const int ksize = args.getInt("ksize", 5);
    const int value = args.getInt("value", 40);
    if (ksize % 2 == 0) fail("--ksize must be odd");

    cv::Mat src = ex1::load(args.image), gray, binary;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::Mat smoothed = applyFilter(gray, filter, ksize);
    cv::Mat gradient = applyOperator(smoothed, op);
    double t = applyThreshold(gradient, binary, method, value);

    double white = static_cast<double>(cv::countNonZero(binary)) / binary.total();
    std::string tText = t >= 0 ? ", T=" + std::to_string(static_cast<int>(t)) : "";
    std::printf("%s(k=%d) -> %s -> %s%s: %.1f%% of the pixels are edge pixels\n",
                filter.c_str(), ksize, op.c_str(), method.c_str(), tText.c_str(), white * 100);

    const std::string tag = filter + "_" + op + "_" + method;
    ex1::save("task7_" + tag + "_binary.png", binary);
    cv::Mat top, bottom, montage;
    cv::hconcat(labelled(src, "input"), labelled(smoothed, filter + " k=" + std::to_string(ksize)), top);
    cv::hconcat(labelled(gradient, op), labelled(binary, method + tText), bottom);
    cv::vconcat(top, bottom, montage);
    ex1::show("Filter -> operator -> threshold", montage, "task7_" + tag + "_steps.png", args.headless);
    if (!args.headless) cv::waitKey(0);
    return 0;
}
