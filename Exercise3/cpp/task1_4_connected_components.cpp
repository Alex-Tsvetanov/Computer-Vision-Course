// Task 1.4: connected components labelling and filtering the components by their statistics.
//
// Part 1 follows the OpenCV sample samples/cpp/connected_components.cpp
// (https://docs.opencv.org/4.8.0/de/d01/samples_2cpp_2connected_components_8cpp-example.html):
// threshold with a trackbar (below 128: objects darker than the threshold, otherwise brighter),
// cv::connectedComponents with 8-connectivity, every label in its own colour.
//
// Part 2 follows https://pyimagesearch.com/2021/02/22/opencv-connected-component-labeling-and-analysis/ :
// cv::connectedComponentsWithStats gives for every component its bounding box, area and centroid;
// components outside --min/max-area, --min/max-w, --min/max-h are dropped, the kept ones form a mask.
//
// Options (same as task1_4_connected_components.py): --thresh (default 100), --min-area (500),
// --max-area (10000), --min-w, --max-w, --min-h, --max-h
#include <cstdio>

#include "common.hpp"

namespace {

cv::Mat img;
int threshval = 100;

cv::Mat binarize(const cv::Mat& gray, int t) {
    cv::Mat bw = t < 128 ? (gray < t) : (gray > t);
    return bw;
}

int labelImage(const cv::Mat& bw, cv::Mat& dst) {
    cv::Mat labelImage(bw.size(), CV_32S);
    int nLabels = cv::connectedComponents(bw, labelImage, 8);
    std::vector<cv::Vec3b> colors(nLabels);
    colors[0] = cv::Vec3b(0, 0, 0);  // background
    std::vector<cv::Scalar> palette = ex3::colors(nLabels - 1);
    for (int label = 1; label < nLabels; ++label) {
        const cv::Scalar& c = palette[label - 1];
        colors[label] = cv::Vec3b(c[0], c[1], c[2]);
    }
    dst.create(bw.size(), CV_8UC3);
    for (int r = 0; r < dst.rows; ++r) {
        for (int c = 0; c < dst.cols; ++c) {
            int label = labelImage.at<int>(r, c);
            dst.at<cv::Vec3b>(r, c) = colors[label];
        }
    }
    return nLabels;
}

void on_trackbar(int, void*) {
    cv::Mat dst;
    labelImage(binarize(img, threshval), dst);
    cv::imshow("Connected Components", dst);
}

}  // namespace

int main(int argc, char** argv) {
    ex3::Args args(argc, argv, "stuff.jpg");
    threshval = args.getInt("thresh", 100);
    const int minArea = args.getInt("min-area", 500), maxArea = args.getInt("max-area", 10000);
    const int minW = args.getInt("min-w", 0), maxW = args.getInt("max-w", 100000);
    const int minH = args.getInt("min-h", 0), maxH = args.getInt("max-h", 100000);

    cv::Mat src = ex3::load(args.image);
    cv::cvtColor(src, img, cv::COLOR_BGR2GRAY);
    const std::string name = ex3::stem(args.image);

    // Part 1: the sample
    cv::Mat bw = binarize(img, threshval), dst;
    int nLabels = labelImage(bw, dst);
    ex3::save("task1_4_" + name + "_binary.png", bw);
    ex3::save("task1_4_" + name + "_components.png", dst);

    // Part 2: statistics of every component and filtering
    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(bw, labels, stats, centroids, 8);
    cv::Mat mask = cv::Mat::zeros(img.size(), CV_8U);
    cv::Mat annotated = src.clone();
    std::vector<int> kept;
    for (int i = 1; i < n; ++i) {
        int x = stats.at<int>(i, cv::CC_STAT_LEFT), y = stats.at<int>(i, cv::CC_STAT_TOP);
        int w = stats.at<int>(i, cv::CC_STAT_WIDTH), h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        bool keep = minArea <= area && area <= maxArea && minW <= w && w <= maxW && minH <= h && h <= maxH;
        if (!keep) continue;
        kept.push_back(i);
        mask.setTo(255, labels == i);
        cv::rectangle(annotated, cv::Point(x, y), cv::Point(x + w - 1, y + h - 1), cv::Scalar(0, 255, 0), 2);
        cv::circle(annotated, cv::Point(cvRound(centroids.at<double>(i, 0)), cvRound(centroids.at<double>(i, 1))), 2,
                   cv::Scalar(0, 0, 255), -1);
    }
    std::printf("%s: threshold %d, %d components (background excluded), %zu kept by area %d..%d, w %d..%d, h %d..%d\n",
                name.c_str(), threshval, nLabels - 1, kept.size(), minArea, maxArea, minW, maxW, minH, maxH);
    if (kept.size() <= 20) {
        std::printf("%5s %4s %4s %4s %4s %6s %7s %7s\n", "label", "x", "y", "w", "h", "area", "cx", "cy");
        for (int i : kept)
            std::printf("%5d %4d %4d %4d %4d %6d %7.1f %7.1f\n", i, stats.at<int>(i, 0), stats.at<int>(i, 1),
                        stats.at<int>(i, 2), stats.at<int>(i, 3), stats.at<int>(i, 4), centroids.at<double>(i, 0),
                        centroids.at<double>(i, 1));
    }
    std::fflush(stdout);
    ex3::putLabel(annotated, std::to_string(kept.size()) + " of " + std::to_string(n - 1) + " components",
                  cv::Point(10, annotated.rows - 10), 0.6);
    ex3::save("task1_4_" + name + "_filtered_mask.png", mask);
    ex3::save("task1_4_" + name + "_filtered.png", annotated);

    if (args.headless) return 0;
    cv::imshow("Image", img);
    cv::imshow("Filtered components", annotated);
    cv::imshow("Filtered mask", mask);
    cv::namedWindow("Connected Components", cv::WINDOW_AUTOSIZE);
    cv::createTrackbar("Threshold", "Connected Components", &threshval, 255, on_trackbar);
    on_trackbar(threshval, nullptr);
    cv::waitKey(0);
    return 0;
}
