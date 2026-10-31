// Task 6: basic thresholding operations.
// https://docs.opencv.org/4.8.0/db/d8e/tutorial_threshold.html
// plus adaptive and Otsu thresholding from https://docs.opencv.org/4.8.0/d7/dd0/tutorial_js_thresholding.html
#include "common.hpp"

namespace {

const int MAX_VALUE = 255;
const int MAX_TYPE = 4;
const int MAX_BINARY_VALUE = 255;
const char* WINDOW = "Threshold Demo";
const char* TRACKBAR_TYPE = "Type: \n 0: Binary \n 1: Binary Inverted \n 2: Truncate \n 3: To Zero \n 4: To Zero Inverted";
const char* TRACKBAR_VALUE = "Value";
const char* TYPE_NAMES[] = {"binary", "binary_inverted", "truncate", "to_zero", "to_zero_inverted"};

int threshold_value = 0;
int threshold_type = 3;
cv::Mat src_gray, dst;

void thresholdDemo(int, void*) {
    cv::threshold(src_gray, dst, threshold_value, MAX_BINARY_VALUE, threshold_type);
    cv::imshow(WINDOW, dst);
}

}  // namespace

int main(int argc, char** argv) {
    ex1::Args args(argc, argv, "stuff.jpg");
    const int value = args.getInt("value", 127);

    cv::Mat src = ex1::load(args.image);
    cv::cvtColor(src, src_gray, cv::COLOR_BGR2GRAY);

    for (int t = 0; t <= MAX_TYPE; ++t) {
        cv::Mat out;
        cv::threshold(src_gray, out, value, MAX_BINARY_VALUE, t);
        ex1::save("task6_" + std::to_string(t) + "_" + TYPE_NAMES[t] + ".png", out);
    }

    // JS tutorial: adaptive thresholding and Otsu's binarization
    cv::Mat sudoku, fixed, mean, gauss, otsu;
    cv::cvtColor(ex1::load("sudoku.png"), sudoku, cv::COLOR_BGR2GRAY);
    cv::threshold(sudoku, fixed, 127, 255, cv::THRESH_BINARY);
    cv::adaptiveThreshold(sudoku, mean, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 11, 2);
    cv::adaptiveThreshold(sudoku, gauss, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, 11, 2);
    ex1::save("task6_sudoku_global127.png", fixed);
    ex1::save("task6_sudoku_adaptive_mean.png", mean);
    ex1::save("task6_sudoku_adaptive_gaussian.png", gauss);
    double otsu_t = cv::threshold(src_gray, otsu, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    std::cout << "Otsu threshold for " << args.image << ": " << otsu_t << "\n";
    ex1::save("task6_otsu.png", otsu);

    if (args.headless) return 0;

    cv::namedWindow(WINDOW, cv::WINDOW_AUTOSIZE);
    cv::createTrackbar(TRACKBAR_TYPE, WINDOW, &threshold_type, MAX_TYPE, thresholdDemo);
    cv::createTrackbar(TRACKBAR_VALUE, WINDOW, &threshold_value, MAX_VALUE, thresholdDemo);
    thresholdDemo(0, nullptr);
    cv::waitKey();
    return 0;
}
