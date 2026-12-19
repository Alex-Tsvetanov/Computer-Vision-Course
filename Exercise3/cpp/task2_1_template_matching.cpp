// Task 2.1: template matching with all six cv::matchTemplate methods, optionally with a mask.
//
// Based on https://docs.opencv.org/4.8.0/de/da9/tutorial_template_matching.html .
// As in the tutorial, the mask is used only by the methods that accept it here: TM_SQDIFF and TM_CCORR_NORMED.
//
// Interactive: "Source Image" with the method trackbar and the "Result window" (the normalized match map).
// Headless: every method is run; for each one the source with the best match and the match map are saved
// side by side, and the best location and raw score are printed.
//
// Options (same as task2_1_template_matching.py): [image] --templ T --mask M
#include <cstdio>

#include "common.hpp"

namespace {

const std::vector<std::pair<std::string, int>> METHODS = {
    {"TM_SQDIFF", cv::TM_SQDIFF}, {"TM_SQDIFF_NORMED", cv::TM_SQDIFF_NORMED}, {"TM_CCORR", cv::TM_CCORR},
    {"TM_CCORR_NORMED", cv::TM_CCORR_NORMED}, {"TM_CCOEFF", cv::TM_CCOEFF}, {"TM_CCOEFF_NORMED", cv::TM_CCOEFF_NORMED}};
const char* image_window = "Source Image";
const char* result_window = "Result window";

cv::Mat img, templ, mask;
int match_method = 0;
const int max_Trackbar = 5;

struct Match {
    cv::Mat display, result;
    cv::Point loc;
    double value;
};

Match matchingMethod(int method) {
    Match m;
    img.copyTo(m.display);
    bool method_accepts_mask = (cv::TM_SQDIFF == method || method == cv::TM_CCORR_NORMED);
    if (!mask.empty() && method_accepts_mask)
        cv::matchTemplate(img, templ, m.result, method, mask);
    else
        cv::matchTemplate(img, templ, m.result, method);

    // the raw best value, before the map is normalized to 0..1 for display as in the tutorial
    double minVal, maxVal;
    cv::Point minLoc, maxLoc;
    cv::minMaxLoc(m.result, &minVal, &maxVal, &minLoc, &maxLoc, cv::Mat());
    cv::normalize(m.result, m.result, 0, 1, cv::NORM_MINMAX, -1, cv::Mat());

    // For SQDIFF and SQDIFF_NORMED, the best matches are lower values. For all the other methods, the higher the better
    if (method == cv::TM_SQDIFF || method == cv::TM_SQDIFF_NORMED) {
        m.loc = minLoc, m.value = minVal;
    } else {
        m.loc = maxLoc, m.value = maxVal;
    }
    cv::rectangle(m.display, m.loc, cv::Point(m.loc.x + templ.cols, m.loc.y + templ.rows), cv::Scalar::all(0), 2, 8, 0);
    cv::rectangle(m.result, m.loc, cv::Point(m.loc.x + templ.cols, m.loc.y + templ.rows), cv::Scalar::all(0), 2, 8, 0);
    return m;
}

cv::Mat sideBySide(const cv::Mat& display, const cv::Mat& result) {
    cv::Mat res8, res8c;
    result.convertTo(res8, CV_8U, 255);
    cv::cvtColor(res8, res8c, cv::COLOR_GRAY2BGR);
    int h = std::max(display.rows, res8c.rows);
    cv::Mat a, b;
    cv::copyMakeBorder(display, a, 0, h - display.rows, 0, 0, cv::BORDER_CONSTANT, cv::Scalar::all(255));
    cv::copyMakeBorder(res8c, b, 0, h - res8c.rows, 0, 0, cv::BORDER_CONSTANT, cv::Scalar::all(255));
    cv::Mat gap(h, 10, CV_8UC3, cv::Scalar::all(255)), out;
    cv::hconcat(std::vector<cv::Mat>{a, gap, b}, out);
    return out;
}

void MatchingMethod(int, void*) {
    Match m = matchingMethod(METHODS[match_method].second);
    cv::imshow(image_window, m.display);
    cv::imshow(result_window, m.result);
}

}  // namespace

int main(int argc, char** argv) {
    ex3::Args args(argc, argv, "Template_Matching_Original_Image.jpg");
    const std::string templName = args.get("templ", "Template_Matching_Template_Image.jpg");
    const std::string maskName = args.get("mask", "");
    img = ex3::load(args.image);
    templ = ex3::load(templName);
    if (!maskName.empty()) mask = ex3::load(maskName);
    const std::string name = ex3::stem(args.image) + (mask.empty() ? "" : "_mask");

    std::printf("%s (%dx%d), template %s (%dx%d)%s\n", ex3::stem(args.image).c_str(), img.cols, img.rows,
                ex3::stem(templName).c_str(), templ.cols, templ.rows,
                mask.empty() ? "" : (", mask " + ex3::stem(maskName)).c_str());
    for (size_t i = 0; i < METHODS.size(); ++i) {
        Match m = matchingMethod(METHODS[i].second);
        bool usedMask = !mask.empty() && (METHODS[i].second == cv::TM_SQDIFF || METHODS[i].second == cv::TM_CCORR_NORMED);
        std::printf("  %zu %-17s best at (%3d, %3d)  value %.6g%s\n", i, METHODS[i].first.c_str(), m.loc.x, m.loc.y,
                    m.value, usedMask ? "  (masked)" : "");
        std::fflush(stdout);
        ex3::save("task2_1_" + name + "_" + std::to_string(i) + "_" + METHODS[i].first + ".png",
                  sideBySide(m.display, m.result));
    }
    if (args.headless) return 0;

    cv::namedWindow(image_window, cv::WINDOW_AUTOSIZE);
    cv::namedWindow(result_window, cv::WINDOW_AUTOSIZE);
    const char* trackbar_label =
        "Method: \n 0: SQDIFF \n 1: SQDIFF NORMED \n 2: TM CCORR \n 3: TM CCORR NORMED \n 4: TM COEFF \n 5: TM COEFF NORMED";
    cv::createTrackbar(trackbar_label, image_window, &match_method, max_Trackbar, MatchingMethod);
    MatchingMethod(0, nullptr);
    cv::waitKey(0);
    return 0;
}
