// Task 2.3: histogram comparison with cv::compareHist.
//
// Based on https://docs.opencv.org/4.8.0/d8/dc8/tutorial_histogram_comparison.html :
// 2D Hue-Saturation histograms (50 x 60 bins) of a base image, its lower half and two test images,
// compared with the four methods Correlation, Chi-Square, Intersection and Bhattacharyya.
//
// Options (same as task2_3_histogram_comparison.py): [base image] --test1 A --test2 B
#include <cstdio>
#include <fstream>

#include "common.hpp"

namespace {

const char* METHOD_NAMES[] = {"Correlation", "Chi-Square", "Intersection", "Bhattacharyya"};

cv::Mat hsHistogram(const cv::Mat& hsv) {
    int h_bins = 50, s_bins = 60;
    int histSize[] = {h_bins, s_bins};
    // hue varies from 0 to 179, saturation from 0 to 255
    float h_ranges[] = {0, 180};
    float s_ranges[] = {0, 256};
    const float* ranges[] = {h_ranges, s_ranges};
    // Use the 0-th and 1-st channels
    int channels[] = {0, 1};
    cv::Mat hist;
    cv::calcHist(&hsv, 1, channels, cv::Mat(), hist, 2, histSize, ranges, true, false);
    cv::normalize(hist, hist, 0, 1, cv::NORM_MINMAX, -1, cv::Mat());
    return hist;
}

// The H-S histogram as an image: rows = hue, columns = saturation, brightness = bin value.
cv::Mat histogramImage(const cv::Mat& hist, int scale = 4) {
    cv::Mat img, big, out;
    hist.convertTo(img, CV_8U, 255);
    cv::resize(img, big, cv::Size(), scale, scale, cv::INTER_NEAREST);
    cv::applyColorMap(big, out, cv::COLORMAP_JET);
    return out;
}

cv::Mat labeled(const cv::Mat& img, const std::string& text, int height = 200) {
    cv::Mat r, out;
    cv::resize(img, r, cv::Size(cvRound(img.cols * double(height) / img.rows), height), 0, 0, cv::INTER_AREA);
    cv::copyMakeBorder(r, out, 0, 26, 0, 6, cv::BORDER_CONSTANT, cv::Scalar::all(255));
    cv::putText(out, text, cv::Point(4, height + 18), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    ex3::Args args(argc, argv, "Histogram_Comparison_Source_0.jpg");
    cv::Mat src_base = ex3::load(args.image);
    cv::Mat src_test1 = ex3::load(args.get("test1", "Histogram_Comparison_Source_1.jpg"));
    cv::Mat src_test2 = ex3::load(args.get("test2", "Histogram_Comparison_Source_2.jpg"));

    // Convert to HSV format; the half image is the lower half of the base image
    cv::Mat hsv_base, hsv_test1, hsv_test2;
    cv::cvtColor(src_base, hsv_base, cv::COLOR_BGR2HSV);
    cv::cvtColor(src_test1, hsv_test1, cv::COLOR_BGR2HSV);
    cv::cvtColor(src_test2, hsv_test2, cv::COLOR_BGR2HSV);
    cv::Mat hsv_half_down = hsv_base(cv::Range(hsv_base.rows / 2, hsv_base.rows), cv::Range(0, hsv_base.cols));

    cv::Mat hist_base = hsHistogram(hsv_base);
    cv::Mat hist_half_down = hsHistogram(hsv_half_down);
    cv::Mat hist_test1 = hsHistogram(hsv_test1);
    cv::Mat hist_test2 = hsHistogram(hsv_test2);

    std::printf("%-14s %10s %10s %10s %10s\n", "method", "Perfect", "Base-Half", "Base-Test1", "Base-Test2");
    std::ofstream csv(ex3::savePath("task2_3_comparison.csv"));
    csv << "method,perfect,base_half,base_test1,base_test2\n";
    for (int compare_method = 0; compare_method < 4; compare_method++) {
        double base_base = cv::compareHist(hist_base, hist_base, compare_method);
        double base_half = cv::compareHist(hist_base, hist_half_down, compare_method);
        double base_test1 = cv::compareHist(hist_base, hist_test1, compare_method);
        double base_test2 = cv::compareHist(hist_base, hist_test2, compare_method);
        std::printf("%-14s %10.4f %10.4f %10.4f %10.4f\n", METHOD_NAMES[compare_method], base_base, base_half,
                    base_test1, base_test2);
        char line[256];
        std::snprintf(line, sizeof line, "%s,%.6f,%.6f,%.6f,%.6f\n", METHOD_NAMES[compare_method], base_base, base_half,
                      base_test1, base_test2);
        csv << line;
    }
    std::printf("(Correlation, Intersection: higher = more similar; Chi-Square, Bhattacharyya: lower = more similar)\n");
    std::fflush(stdout);
    csv.close();
    std::cout << "saved output/task2_3_comparison.csv\n";

    cv::Mat half_bgr = src_base(cv::Range(src_base.rows / 2, src_base.rows), cv::Range::all());
    cv::Mat images, hists;
    cv::hconcat(std::vector<cv::Mat>{labeled(src_base, "base"), labeled(half_bgr, "half (lower)"),
                                     labeled(src_test1, "test 1"), labeled(src_test2, "test 2")},
                images);
    cv::hconcat(std::vector<cv::Mat>{labeled(histogramImage(hist_base), "H-S base"),
                                     labeled(histogramImage(hist_half_down), "H-S half"),
                                     labeled(histogramImage(hist_test1), "H-S test 1"),
                                     labeled(histogramImage(hist_test2), "H-S test 2")},
                hists);
    ex3::show("Images", images, "task2_3_images.png", args.headless);
    ex3::show("H-S histograms (rows: hue 0..180, columns: saturation 0..256)", hists, "task2_3_hs_histograms.png",
              args.headless);
    if (!args.headless) cv::waitKey(0);
    return 0;
}
