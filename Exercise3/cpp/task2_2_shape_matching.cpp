// Task 2.2: shape comparison - Shape Context and Hausdorff distances (shape module), Hu moments (cv::matchShapes).
//
// Based on the shape module sample modules/shape/samples/shape_example.cpp
// (https://docs.opencv.org/4.8.0/d0/d38/modules_2shape_2samples_2shape_example_8cpp-example.html).
// The 20 silhouettes in ../data/shape_sample come in pairs of the same object: (1, 2), (3, 4), ... (19, 20).
// The query is compared with the 19 others; the sample uses only the Shape Context distance, here the
// Hausdorff distance (same 300 sampled contour points) and cv::matchShapes (Hu moment invariants of the
// largest outer contour, CONTOURS_MATCH_I1) are compared too.
//
//   build/task2_2_shape_matching 5          query shape_sample/5.png (default 1)
//   build/task2_2_shape_matching --all      every query; how often the best match is the pair partner
#include <cfloat>
#include <cstdio>

#include <opencv2/core/utility.hpp>
#include <opencv2/shape.hpp>

#include "common.hpp"

namespace {

const int N_SHAPES = 20;
const char* METHODS[] = {"shape context", "hausdorff", "hu moments"};

// All contour points of the image, padded with repeats to at least n, shuffled; the first n are kept.
std::vector<cv::Point> simpleContour(const cv::Mat& currentQuery, int n = 300) {
    std::vector<std::vector<cv::Point>> _contoursQuery;
    std::vector<cv::Point> contoursQuery;
    cv::findContours(currentQuery, _contoursQuery, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
    for (size_t border = 0; border < _contoursQuery.size(); border++)
        for (size_t p = 0; p < _contoursQuery[border].size(); p++) contoursQuery.push_back(_contoursQuery[border][p]);

    // In case actual number of points is less than n
    int dummy = 0;
    for (int add = static_cast<int>(contoursQuery.size()) - 1; add < n; add++)
        contoursQuery.push_back(contoursQuery[dummy++]);  // adding dummy values

    // Uniformly sampling
    cv::randShuffle(contoursQuery);
    std::vector<cv::Point> cont;
    for (int i = 0; i < n; i++) cont.push_back(contoursQuery[i]);
    return cont;
}

// The largest external contour, for cv::matchShapes.
std::vector<cv::Point> outerContour(const cv::Mat& img) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    return *std::max_element(contours.begin(), contours.end(), [](const auto& a, const auto& b) {
        return cv::contourArea(a) < cv::contourArea(b);
    });
}

cv::Mat loadShape(int index) {
    std::string path = std::string(DATA_DIR) + "/shape_sample/" + std::to_string(index) + ".png";
    cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        std::cerr << "Could not read the image: " << path << "\n";
        std::exit(1);
    }
    return img;
}

int partner(int i) { return i % 2 == 1 ? i + 1 : i - 1; }

cv::Mat tile(const cv::Mat& img, const std::string& label, cv::Scalar color, int size = 150) {
    cv::Mat r, t;
    cv::resize(img, r, cv::Size(size, size), 0, 0, cv::INTER_LINEAR_EXACT);
    cv::cvtColor(r, t, cv::COLOR_GRAY2BGR);
    cv::rectangle(t, cv::Point(0, 0), cv::Point(size - 1, size - 1), color, 2);
    ex3::putLabel(t, label, cv::Point(6, size - 8), 0.45);
    return t;
}

}  // namespace

int main(int argc, char** argv) {
    ex3::Args args(argc, argv, "1", {"all"});
    const bool all = args.has("all");
    const int query = std::stoi(args.image);
    if (query < 1 || query > N_SHAPES) {
        std::cerr << "query must be between 1 and 20\n";
        return 1;
    }

    cv::Ptr<cv::ShapeContextDistanceExtractor> mysc = cv::createShapeContextDistanceExtractor();
    cv::Ptr<cv::HausdorffDistanceExtractor> hd = cv::createHausdorffDistanceExtractor();
    std::vector<cv::Mat> images(N_SHAPES + 1);
    std::vector<std::vector<cv::Point>> contours(N_SHAPES + 1), outers(N_SHAPES + 1);
    for (int i = 1; i <= N_SHAPES; ++i) images[i] = loadShape(i);
    for (int i = 1; i <= N_SHAPES; ++i) contours[i] = simpleContour(images[i]);
    for (int i = 1; i <= N_SHAPES; ++i) outers[i] = outerContour(images[i]);

    std::vector<int> queries;
    if (all)
        for (int i = 1; i <= N_SHAPES; ++i) queries.push_back(i);
    else
        queries.push_back(query);

    int correct[3] = {0, 0, 0};
    int best[3] = {0, 0, 0};
    std::vector<cv::Mat> tiles;
    for (int q : queries) {
        if (!all) {
            std::printf("query shape_sample/%d.png\n", q);
            std::printf("  %4s %14s %11s %11s\n", "test", "shape context", "hausdorff", "hu (I1)");
        }
        double bestDis[3] = {DBL_MAX, DBL_MAX, DBL_MAX};
        for (int ii = 1; ii <= N_SHAPES; ++ii) {
            if (ii == q) continue;
            double d[3];
            d[0] = mysc->computeDistance(contours[q], contours[ii]);
            d[1] = hd->computeDistance(contours[q], contours[ii]);
            d[2] = cv::matchShapes(outers[q], outers[ii], cv::CONTOURS_MATCH_I1, 0);
            for (int m = 0; m < 3; ++m)
                if (d[m] < bestDis[m]) bestDis[m] = d[m], best[m] = ii;
            if (!all) std::printf("  %4d %14.4f %11.2f %11.4f\n", ii, d[0], d[1], d[2]);
        }
        for (int m = 0; m < 3; ++m) correct[m] += best[m] == partner(q);
        std::printf("query %2d: best match ", q);
        for (int m = 0; m < 3; ++m) std::printf(" %s%s %2d", m ? " " : "", METHODS[m], best[m]);
        std::printf("   (pair partner %d)\n", partner(q));
        std::fflush(stdout);

        // montage: query, then the best match of every method (green = pair partner, red = another shape)
        tiles = {tile(images[q], "query " + std::to_string(q), cv::Scalar(255, 0, 0))};
        for (int m = 0; m < 3; ++m) {
            bool ok = best[m] == partner(q);
            tiles.push_back(tile(images[best[m]], std::string(METHODS[m]) + ": " + std::to_string(best[m]),
                                 ok ? cv::Scalar(0, 160, 0) : cv::Scalar(0, 0, 255)));
        }
        if (!all) {
            cv::Mat montage;
            cv::hconcat(tiles, montage);
            ex3::save("task2_2_query" + std::to_string(q) + ".png", montage);
        }
    }
    if (all)
        std::printf("best match = pair partner: shape context %d/%zu, hausdorff %d/%zu, hu moments %d/%zu\n", correct[0],
                    queries.size(), correct[1], queries.size(), correct[2], queries.size());

    if (args.headless || all) return 0;
    // as in the sample: the query, then the best Shape Context match
    cv::Size sz2Sh(300, 300);
    cv::Mat queryToShow, bestToShow, montage;
    cv::resize(images[query], queryToShow, sz2Sh, 0, 0, cv::INTER_LINEAR_EXACT);
    cv::resize(images[best[0]], bestToShow, sz2Sh, 0, 0, cv::INTER_LINEAR_EXACT);
    cv::imshow("QUERY", queryToShow);
    cv::imshow("BEST MATCH", bestToShow);
    cv::moveWindow("BEST MATCH", sz2Sh.width + 50, 0);
    cv::hconcat(tiles, montage);
    cv::imshow("Best match per method", montage);
    cv::waitKey();
    return 0;
}
