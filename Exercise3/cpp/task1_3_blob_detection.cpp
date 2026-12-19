// Task 1.3: blob detection with cv::SimpleBlobDetector, filtering by colour, area, circularity,
// convexity and inertia.
//
// Following https://learnopencv.com/blob-detection-using-opencv-python-c/ .
// The default image ../data/blobs.png (made by py/make_data.py) has one row of shapes per filter:
// circles of growing size (area), ellipses of growing elongation (inertia), polygons with 3..8 corners
// (circularity), concave shapes (convexity), and light circles on a dark panel (colour).
//
// Headless: runs a list of experiments, each switching on one filter, and saves one image per experiment.
// Interactive: one window with a trackbar per filter (0 = filter off), the keypoints are redrawn live.
#include <cmath>
#include <cstdio>
#include <tuple>

#include <opencv2/features2d.hpp>

#include "common.hpp"

namespace {

// Every filter off except a broad area range (which drops specks and the large dark panel).
cv::SimpleBlobDetector::Params baseParams() {
    cv::SimpleBlobDetector::Params params;
    params.minThreshold = 10;
    params.maxThreshold = 200;
    params.filterByColor = false;
    params.filterByArea = true;
    params.minArea = 100;
    params.maxArea = 20000;
    params.filterByCircularity = false;
    params.filterByConvexity = false;
    params.filterByInertia = false;
    return params;
}

// The parameters from the learnopencv article.
cv::SimpleBlobDetector::Params learnopencvParams() {
    cv::SimpleBlobDetector::Params params;
    params.minThreshold = 10;
    params.maxThreshold = 200;
    params.filterByArea = true;
    params.minArea = 1500;
    params.filterByCircularity = true;
    params.minCircularity = 0.1f;
    params.filterByConvexity = true;
    params.minConvexity = 0.87f;
    params.filterByInertia = true;
    params.minInertiaRatio = 0.01f;
    return params;
}

struct Experiment {
    std::string key, title;
    cv::SimpleBlobDetector::Params params;
};

std::vector<Experiment> experiments() {
    std::vector<Experiment> out = {{"default", "default parameters", cv::SimpleBlobDetector::Params()},
                                   {"learnopencv", "learnopencv: area>1500 circ>0.1 conv>0.87 inertia>0.01",
                                    learnopencvParams()},
                                   {"none", "area 100..20000 only", baseParams()}};
    cv::SimpleBlobDetector::Params p = baseParams();
    p.minArea = 1500;
    out.push_back({"area", "area 1500..20000", p});
    p = baseParams();
    p.filterByCircularity = true, p.minCircularity = 0.8f;
    out.push_back({"circularity", "circularity >= 0.8", p});
    p = baseParams();
    p.filterByConvexity = true, p.minConvexity = 0.95f;
    out.push_back({"convexity", "convexity >= 0.95", p});
    p = baseParams();
    p.filterByConvexity = true, p.minConvexity = 0.01f, p.maxConvexity = 0.95f;
    out.push_back({"concave", "convexity < 0.95", p});
    p = baseParams();
    p.filterByInertia = true, p.minInertiaRatio = 0.5f;
    out.push_back({"inertia", "inertia ratio >= 0.5", p});
    p = baseParams();
    p.filterByColor = true, p.blobColor = 0;
    out.push_back({"dark", "color = 0 (dark blobs)", p});
    p = baseParams();
    p.filterByColor = true, p.blobColor = 255;
    out.push_back({"light", "color = 255 (light blobs)", p});
    return out;
}

std::vector<cv::KeyPoint> detectAndDraw(const cv::Mat& im, const cv::SimpleBlobDetector::Params& params,
                                        const std::string& title, cv::Mat& out) {
    cv::Ptr<cv::SimpleBlobDetector> detector = cv::SimpleBlobDetector::create(params);
    std::vector<cv::KeyPoint> keypoints;
    detector->detect(im, keypoints);
    // Draw detected blobs as red circles.
    // DrawMatchesFlags::DRAW_RICH_KEYPOINTS flag ensures the size of the circle corresponds to the size of blob
    cv::drawKeypoints(im, keypoints, out, cv::Scalar(0, 0, 255), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
    ex3::putLabel(out, title + ": " + std::to_string(keypoints.size()) + " blobs", cv::Point(10, im.rows - 10), 0.6,
                  cv::Scalar(0, 0, 255));
    return keypoints;
}

const char* BAR_AREA = "Min area";
const char* BAR_CIRC = "Min circularity %";
const char* BAR_CONV = "Min convexity %";
const char* BAR_INERTIA = "Min inertia %";
const char* BAR_COLOR = "Color 0 off 1 dark 2 light";
const char* WINDOW = "Blob detection";
cv::Mat g_im;

void update(int, void*) {
    cv::SimpleBlobDetector::Params params = baseParams();
    params.minArea = static_cast<float>(std::max(cv::getTrackbarPos(BAR_AREA, WINDOW), 1));
    int circ = cv::getTrackbarPos(BAR_CIRC, WINDOW), conv = cv::getTrackbarPos(BAR_CONV, WINDOW);
    int inertia = cv::getTrackbarPos(BAR_INERTIA, WINDOW), color = cv::getTrackbarPos(BAR_COLOR, WINDOW);
    params.filterByCircularity = circ > 0, params.minCircularity = circ / 100.0f;
    params.filterByConvexity = conv > 0, params.minConvexity = conv / 100.0f;
    params.filterByInertia = inertia > 0, params.minInertiaRatio = inertia / 100.0f;
    params.filterByColor = color > 0, params.blobColor = color == 1 ? 0 : 255;
    cv::Mat out;
    detectAndDraw(g_im, params, "trackbars", out);
    cv::imshow(WINDOW, out);
}

}  // namespace

int main(int argc, char** argv) {
    ex3::Args args(argc, argv, "blobs.png");
    cv::Mat im = ex3::load(args.image);
    const std::string name = ex3::stem(args.image);

    std::vector<Experiment> exps = experiments();
    for (size_t i = 0; i < exps.size(); ++i) {
        cv::Mat out;
        std::vector<cv::KeyPoint> keypoints = detectAndDraw(im, exps[i].params, exps[i].title, out);
        std::stable_sort(keypoints.begin(), keypoints.end(), [](const cv::KeyPoint& a, const cv::KeyPoint& b) {
            return std::make_tuple(std::lround(a.pt.y), a.pt.x) < std::make_tuple(std::lround(b.pt.y), b.pt.x);
        });
        std::printf("%12s: %2zu blobs ", exps[i].key.c_str(), keypoints.size());
        for (const cv::KeyPoint& k : keypoints) std::printf(" (%.0f,%.0f)", k.pt.x, k.pt.y);
        std::printf("\n");
        std::fflush(stdout);
        ex3::save("task1_3_" + name + "_" + std::to_string(i) + "_" + exps[i].key + ".png", out);
    }
    if (args.headless) return 0;

    g_im = im;
    cv::namedWindow(WINDOW);
    static int area = 1500, circ = 0, conv = 0, inertia = 0, color = 0;
    cv::createTrackbar(BAR_AREA, WINDOW, &area, 10000, update);
    cv::createTrackbar(BAR_CIRC, WINDOW, &circ, 100, update);
    cv::createTrackbar(BAR_CONV, WINDOW, &conv, 100, update);
    cv::createTrackbar(BAR_INERTIA, WINDOW, &inertia, 100, update);
    cv::createTrackbar(BAR_COLOR, WINDOW, &color, 2, update);
    update(0, nullptr);
    cv::waitKey(0);
    return 0;
}
