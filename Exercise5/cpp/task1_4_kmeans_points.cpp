// Task 1.4a: k-means clustering of random 2-D points.
//
// https://docs.opencv.org/4.8.0/d9/dde/samples_2cpp_2kmeans_8cpp-example.html
// Each round draws 2-5 Gaussian clusters with up to 1000 points in total, shuffles them and clusters them with
// cv::kmeans (k-means++ init, 3 attempts). Points are coloured by cluster; the circles are the cluster centers.
//
// The sample uses its own cv::RNG(12345); here every random number comes from the global RNG (cv::randu, cv::randn,
// cv::randShuffle, kmeans itself) seeded with cv::setRNGSeed(12345), so Python and C++ draw exactly the same data.
// Interactive: any key = next round, ESC or q = quit. Headless: --rounds rounds (default 3).
#include <cstdio>

#include "common.hpp"

namespace {

// Random integer in [a, b) from the global RNG (same call as cv.randu in the Python version).
int uniform(int a, int b) {
    cv::Mat v(1, 1, CV_32S);
    cv::randu(v, cv::Scalar(a), cv::Scalar(b));
    return v.at<int>(0, 0);
}

std::string formatCenters(std::vector<cv::Point2f> pts) {
    std::sort(pts.begin(), pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.x != b.x ? a.x < b.x : a.y < b.y;
    });
    std::string s;
    char buf[64];
    for (const auto& p : pts) {
        std::snprintf(buf, sizeof buf, "%s(%.0f, %.0f)", s.empty() ? "" : "  ", p.x, p.y);
        s += buf;
    }
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    ex5::Args args(argc, argv, "");
    const int rounds = args.getInt("rounds", 3);

    const int MAX_CLUSTERS = 5;
    cv::Scalar colorTab[] = {cv::Scalar(0, 0, 255), cv::Scalar(0, 255, 0), cv::Scalar(255, 100, 100),
                             cv::Scalar(255, 0, 255), cv::Scalar(0, 255, 255)};

    cv::Mat img(500, 500, CV_8UC3);
    cv::setRNGSeed(12345);

    for (int rnd = 1;; ++rnd) {
        int k, clusterCount = uniform(2, MAX_CLUSTERS + 1);
        int i, sampleCount = uniform(1, 1001);
        cv::Mat points(sampleCount, 1, CV_32FC2), labels;

        clusterCount = std::min(clusterCount, sampleCount);
        std::vector<cv::Point2f> centers, trueCenters;

        /* generate random sample from multigaussian distribution */
        for (k = 0; k < clusterCount; k++) {
            cv::Point center;
            center.x = uniform(0, img.cols);
            center.y = uniform(0, img.rows);
            trueCenters.emplace_back(static_cast<float>(center.x), static_cast<float>(center.y));
            cv::Mat pointChunk = points.rowRange(k * sampleCount / clusterCount,
                                                 k == clusterCount - 1 ? sampleCount : (k + 1) * sampleCount / clusterCount);
            cv::randn(pointChunk, cv::Scalar(center.x, center.y), cv::Scalar(img.cols * 0.05, img.rows * 0.05));
        }

        cv::randShuffle(points, 1);

        double compactness = cv::kmeans(points, clusterCount, labels,
                                        cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 10, 1.0), 3,
                                        cv::KMEANS_PP_CENTERS, centers);

        img = cv::Scalar::all(0);

        for (i = 0; i < sampleCount; i++) {
            int clusterIdx = labels.at<int>(i);
            cv::Point ipt = points.at<cv::Point2f>(i);
            cv::circle(img, ipt, 2, colorTab[clusterIdx], cv::FILLED, cv::LINE_AA);
        }
        for (i = 0; i < static_cast<int>(centers.size()); ++i) {
            cv::Point2f c = centers[i];
            cv::circle(img, c, 40, colorTab[i], 1, cv::LINE_AA);
        }

        std::printf("round %d: %d points, %d clusters, compactness %.1f\n", rnd, sampleCount, clusterCount, compactness);
        std::printf("  true centers:  %s\n", formatCenters(trueCenters).c_str());
        std::printf("  k-means:       %s\n", formatCenters(centers).c_str());
        ex5::show("clusters", img, "task1_4_kmeans_points_" + std::to_string(rnd) + ".png", args.headless);

        if (args.headless) {
            if (rnd >= rounds) break;
        } else {
            char key = static_cast<char>(cv::waitKey());
            if (key == 27 || key == 'q' || key == 'Q')  // 'ESC'
                break;
        }
    }
    return 0;
}
