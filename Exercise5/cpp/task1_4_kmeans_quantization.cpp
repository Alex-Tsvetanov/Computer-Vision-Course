// Task 1.4b: colour quantization with k-means.
//
// C++ port of the third example of https://docs.opencv.org/4.8.0/d1/d5c/tutorial_py_kmeans_opencv.html :
// every pixel is a 3-D sample (B, G, R); cv::kmeans groups them into K clusters and each pixel is replaced by
// its cluster center, so the image keeps only K colours. Run for each K in --k (default 2,4,8; the tutorial uses 8).
#include <cmath>
#include <cstdio>
#include <sstream>

#include "common.hpp"

int main(int argc, char** argv) {
    ex5::Args args(argc, argv, "home.jpg");
    const std::string ks = args.get("k", "2,4,8");

    cv::Mat img = ex5::load(args.image);
    const std::string name = ex5::stem(args.image);

    // one row per pixel, converted to float
    cv::Mat Z;
    img.reshape(1, static_cast<int>(img.total())).convertTo(Z, CV_32F);

    // define criteria, number of clusters(K) and apply kmeans()
    cv::TermCriteria criteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 10, 1.0);
    cv::setRNGSeed(12345);  // KMEANS_RANDOM_CENTERS draws from the global RNG; fixed seed = repeatable result

    ex5::show("original", img, "task1_4_" + name + "_original.png", args.headless);
    std::stringstream ss(ks);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int K = std::stoi(item);
        cv::Mat label, center;
        double ret = cv::kmeans(Z, K, label, criteria, 10, cv::KMEANS_RANDOM_CENTERS, center);

        // Now convert back into uint8 (truncating, like np.uint8), and make original image
        std::vector<cv::Vec3b> colours(K);
        for (int i = 0; i < K; i++)
            for (int c = 0; c < 3; c++) colours[i][c] = static_cast<uchar>(center.at<float>(i, c));
        cv::Mat res2(img.size(), CV_8UC3);
        for (int i = 0; i < label.rows; i++) res2.at<cv::Vec3b>(i / img.cols, i % img.cols) = colours[label.at<int>(i)];

        // mean distance of a pixel to its colour (the compactness is the sum of squared distances)
        double rmse = std::sqrt(ret / Z.rows);
        std::printf("K = %2d: compactness %.4g, RMS colour error %.1f, colours (BGR):", K, ret, rmse);
        for (const auto& c : colours) std::printf(" (%d,%d,%d)", c[0], c[1], c[2]);
        std::printf("\n");
        ex5::show("K = " + std::to_string(K), res2, "task1_4_" + name + "_k" + std::to_string(K) + ".png",
                  args.headless);
    }

    if (!args.headless) cv::waitKey(0);
    return 0;
}
