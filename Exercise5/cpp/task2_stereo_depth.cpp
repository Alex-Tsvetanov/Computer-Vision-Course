// Task 2: epipolar geometry and depth from a stereo pair with StereoBM and StereoSGBM.
//
// Following https://learnopencv.com/introduction-to-epipolar-geometry-and-stereo-vision :
//   1. epipolar geometry: SIFT matches (ratio test 0.7) -> fundamental matrix (cv::findFundamentalMat, LMEDS)
//      -> epipolar lines of 15 inlier matches drawn in both images (cv::computeCorrespondEpilines).
//      Aloe is an already rectified pair, so the lines must come out horizontal;
//   2. disparity: cv::StereoBM (gray, block 15) and cv::StereoSGBM (colour, block 5), 224 disparities;
//   3. depth: Z = f * B / d; relative (1 / d) unless --focal (px) and --baseline (mm) are given.
// If data/<left>GT.png exists (aloeGT.png), each disparity map is scored against it.
//
// Options (same as task2_stereo_depth.py): --right IMG, --num-disparities N, --focal F, --baseline B.
// Interactive mode: trackbars for the StereoBM parameters; click a pixel to print its disparity and depth.
#include <cmath>
#include <cstdio>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>

#include "common.hpp"

namespace {

double percentile(std::vector<float> v, double p) {
    // same definition as numpy.percentile (linear interpolation)
    std::sort(v.begin(), v.end());
    double pos = p / 100.0 * (v.size() - 1);
    size_t i = static_cast<size_t>(pos);
    double f = pos - i;
    return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

std::vector<float> validValues(const cv::Mat& m) {
    std::vector<float> v;
    for (int y = 0; y < m.rows; y++)
        for (int x = 0; x < m.cols; x++)
            if (m.at<float>(y, x) > 0) v.push_back(m.at<float>(y, x));
    return v;
}

// img1 - image on which we draw the epilines for the points in img2 (learnopencv drawlines)
void drawEpilines(cv::Mat& img1, cv::Mat& img2, const std::vector<cv::Vec3f>& lines,
                  const std::vector<cv::Point2f>& pts1, const std::vector<cv::Point2f>& pts2) {
    const int c = img1.cols;
    for (int i = 0; i < static_cast<int>(lines.size()); i++) {
        const cv::Vec3f& r = lines[i];
        cv::Scalar color((i * 67 + 40) % 256, (i * 137 + 80) % 256, (i * 199 + 120) % 256);
        cv::Point p0(0, static_cast<int>(-r[2] / r[1]));
        cv::Point p1(c, static_cast<int>(-(r[2] + r[0] * c) / r[1]));
        cv::line(img1, p0, p1, color, 2, cv::LINE_AA);
        cv::circle(img1, cv::Point(static_cast<int>(pts1[i].x), static_cast<int>(pts1[i].y)), 8, color, -1);
        cv::circle(img2, cv::Point(static_cast<int>(pts2[i].x), static_cast<int>(pts2[i].y)), 8, color, -1);
    }
}

void epipolar(const cv::Mat& left, const cv::Mat& right, bool headless) {
    cv::Mat gray1, gray2;
    cv::cvtColor(left, gray1, cv::COLOR_BGR2GRAY);
    cv::cvtColor(right, gray2, cv::COLOR_BGR2GRAY);
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create();
    std::vector<cv::KeyPoint> kp1, kp2;
    cv::Mat des1, des2;
    sift->detectAndCompute(gray1, cv::noArray(), kp1, des1);
    sift->detectAndCompute(gray2, cv::noArray(), kp2, des2);

    // brute-force kNN matching (deterministic, unlike FLANN) and Lowe's ratio test
    std::vector<std::vector<cv::DMatch>> matches;
    cv::BFMatcher(cv::NORM_L2).knnMatch(des1, des2, matches, 2);
    std::vector<cv::Point2f> pts1, pts2;
    for (const auto& m : matches)
        if (m.size() == 2 && m[0].distance < 0.7f * m[1].distance) {
            pts1.push_back(kp1[m[0].queryIdx].pt);
            pts2.push_back(kp2[m[0].trainIdx].pt);
        }
    const size_t good = pts1.size();

    cv::setRNGSeed(0);  // LMEDS samples random point subsets
    std::vector<uchar> mask;
    cv::Mat F = cv::findFundamentalMat(pts1, pts2, cv::FM_LMEDS, 3, 0.99, mask);
    std::vector<cv::Point2f> in1, in2;
    std::vector<float> dy;
    for (size_t i = 0; i < mask.size(); i++)
        if (mask[i]) {
            in1.push_back(pts1[i]);
            in2.push_back(pts2[i]);
            dy.push_back(std::abs(pts1[i].y - pts2[i].y));
        }
    std::printf("SIFT: %zu / %zu keypoints, %zu good matches, %zu inliers of F\nF =\n", kp1.size(), kp2.size(), good,
                in1.size());
    for (int r = 0; r < 3; r++) {
        std::printf(" ");
        for (int c = 0; c < 3; c++) std::printf(" %12.4g", F.at<double>(r, c));
        std::printf("\n");
    }
    std::printf("inliers: median |y_left - y_right| = %.2f px (0 for a rectified pair)\n", percentile(dy, 50));

    // epipolar lines of 15 evenly spaced inliers, drawn in the other image
    std::vector<cv::Point2f> p1, p2;
    for (int k = 0; k < 15; k++) {
        size_t i = static_cast<size_t>(k * (in1.size() - 1) / 14.0);
        p1.push_back(in1[i]);
        p2.push_back(in2[i]);
    }
    std::vector<cv::Vec3f> lines1, lines2;
    cv::computeCorrespondEpilines(p2, 2, F, lines1);
    cv::computeCorrespondEpilines(p1, 1, F, lines2);
    double maxAngle = 0;
    for (const auto* lines : {&lines1, &lines2})
        for (const auto& l : *lines) {
            double a = std::atan2(-l[0], l[1]) * 180 / CV_PI;
            a = std::fmod(a + 90 + 360, 180.0) - 90;
            maxAngle = std::max(maxAngle, std::abs(a));
        }
    std::printf("epipolar lines: max |angle to horizontal| = %.2f deg\n", maxAngle);
    cv::Mat img1 = left.clone(), img2 = right.clone(), both;
    drawEpilines(img1, img2, lines1, p1, p2);
    drawEpilines(img2, img1, lines2, p2, p1);
    cv::hconcat(img1, img2, both);
    cv::resize(both, both, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
    ex5::show("Epipolar lines (left | right)", both, "task2_epilines.png", headless);
}

cv::Mat colourDisparity(const cv::Mat& disp, int numDisparities) {
    // float32 multiply and truncation, exactly like the numpy code of the Python version
    cv::Mat vis(disp.size(), CV_8U);
    const float k = static_cast<float>(255.0 / numDisparities);
    for (int y = 0; y < disp.rows; y++)
        for (int x = 0; x < disp.cols; x++)
            vis.at<uchar>(y, x) = static_cast<uchar>(std::clamp(disp.at<float>(y, x) * k, 0.0f, 255.0f));
    cv::applyColorMap(vis, vis, cv::COLORMAP_JET);
    vis.setTo(cv::Scalar::all(0), disp <= 0);
    return vis;
}

// Z = f * B / d (mm) if f and B are known, otherwise 1 / d; 0 where the disparity is invalid.
cv::Mat depthMap(const cv::Mat& disp, double focal, double baseline) {
    cv::Mat depth = cv::Mat::zeros(disp.size(), CV_32F);
    const double k = focal > 0 && baseline > 0 ? focal * baseline : 1.0;
    for (int y = 0; y < disp.rows; y++)
        for (int x = 0; x < disp.cols; x++) {
            float d = disp.at<float>(y, x);
            if (d > 0) depth.at<float>(y, x) = static_cast<float>(k / d);
        }
    return depth;
}

cv::Mat colourDepth(const cv::Mat& depth) {
    std::vector<float> v = validValues(depth);
    cv::Mat vis = cv::Mat::zeros(depth.size(), CV_8U);
    if (!v.empty()) {
        double lo = percentile(v, 1), hi = percentile(v, 99);
        for (int y = 0; y < depth.rows; y++)
            for (int x = 0; x < depth.cols; x++) {
                float z = depth.at<float>(y, x);
                // near = 255 (red), far = 0 (blue)
                if (z > 0) vis.at<uchar>(y, x) = static_cast<uchar>(std::clamp(255 * (hi - z) / (hi - lo), 0.0, 255.0));
            }
    }
    cv::applyColorMap(vis, vis, cv::COLORMAP_JET);
    vis.setTo(cv::Scalar::all(0), depth <= 0);
    return vis;
}

void score(const char* name, const cv::Mat& disp, const cv::Mat& gt) {
    if (gt.empty()) return;
    long known = 0, valid = 0, bad1 = 0, bad2 = 0;
    double sum = 0;
    for (int y = 0; y < gt.rows; y++)
        for (int x = 0; x < gt.cols; x++) {
            float g = gt.at<float>(y, x), d = disp.at<float>(y, x);
            if (g <= 0) continue;
            ++known;
            if (d <= 0) continue;
            ++valid;
            double e = std::abs(d - g);
            bad1 += e > 1;
            bad2 += e > 2;
            sum += e;
        }
    std::printf("%-6s coverage %5.1f%%   error > 1 px: %5.1f%%   error > 2 px: %5.1f%%   mean abs. error %.2f px\n",
                name, 100.0 * valid / known, 100.0 * bad1 / valid, 100.0 * bad2 / valid, sum / valid);
}

struct State {
    cv::Ptr<cv::StereoBM> bm;
    cv::Mat grayL, grayR, dispBM, dispSGBM, depth;
    std::string unit;
};
const char* WIN = "Disparity StereoBM";

void onMouse(int event, int x, int y, int, void* p) {
    auto* s = static_cast<State*>(p);
    if (event != cv::EVENT_LBUTTONDOWN) return;
    int xs = 2 * x, ys = 2 * y;
    std::printf("(%d, %d): BM d = %.1f, SGBM d = %.1f, depth = %.4g %s\n", xs, ys, s->dispBM.at<float>(ys, xs),
                s->dispSGBM.at<float>(ys, xs), s->depth.at<float>(ys, xs), s->unit.c_str());
}

void update(int, void* p) {
    auto* s = static_cast<State*>(p);
    s->bm->setNumDisparities(std::max(1, cv::getTrackbarPos("numDisparities", WIN)) * 16);
    s->bm->setBlockSize(cv::getTrackbarPos("blockSize", WIN) * 2 + 5);
    s->bm->setUniquenessRatio(cv::getTrackbarPos("uniquenessRatio", WIN));
    s->bm->setSpeckleWindowSize(cv::getTrackbarPos("speckleWindowSize", WIN) * 2);
    s->bm->setSpeckleRange(cv::getTrackbarPos("speckleRange", WIN));
    s->bm->setTextureThreshold(cv::getTrackbarPos("textureThreshold", WIN));
    cv::Mat raw, vis;
    s->bm->compute(s->grayL, s->grayR, raw);
    raw.convertTo(s->dispBM, CV_32F, 1.0 / 16);
    cv::resize(colourDisparity(s->dispBM, s->bm->getNumDisparities()), vis, cv::Size(), 0.5, 0.5, cv::INTER_NEAREST);
    cv::imshow(WIN, vis);
}

}  // namespace

int main(int argc, char** argv) {
    ex5::Args args(argc, argv, "aloeL.jpg");
    const int nd = args.getInt("num-disparities", 224);
    const double focal = args.getDouble("focal", 0), baseline = args.getDouble("baseline", 0);

    cv::Mat left = ex5::load(args.image);
    std::string rightName = args.get("right", "");
    if (rightName.empty()) {
        ex5::fs::path p(args.image);
        std::string base = p.filename().string();
        size_t k = base.find("L.");
        if (k != std::string::npos) base.replace(k, 2, "R.");
        rightName = (p.parent_path() / base).string();
    }
    cv::Mat right = ex5::load(rightName);
    std::string gtName = ex5::fs::path(args.image).filename().string();
    for (const char* ext : {"L.jpg", "L.png"}) {
        size_t k = gtName.find(ext);
        if (k != std::string::npos) gtName.replace(k, 5, "GT.png");
    }
    cv::Mat gt = cv::imread(std::string(DATA_DIR) + "/" + gtName, cv::IMREAD_GRAYSCALE);
    if (!gt.empty()) gt.convertTo(gt, CV_32F);

    // --- 1. epipolar geometry
    epipolar(left, right, args.headless);

    // --- 2. disparity
    State s;
    cv::cvtColor(left, s.grayL, cv::COLOR_BGR2GRAY);
    cv::cvtColor(right, s.grayR, cv::COLOR_BGR2GRAY);
    s.bm = cv::StereoBM::create(nd, 15);
    cv::Mat raw;
    s.bm->compute(s.grayL, s.grayR, raw);
    raw.convertTo(s.dispBM, CV_32F, 1.0 / 16);  // fixed point, 4 fractional bits

    const int block = 5;
    cv::Ptr<cv::StereoSGBM> sgbm = cv::StereoSGBM::create(0, nd, block, 8 * 3 * block * block, 32 * 3 * block * block,
                                                          1, 0, 10, 100, 2);
    sgbm->compute(left, right, raw);
    raw.convertTo(s.dispSGBM, CV_32F, 1.0 / 16);

    for (auto [name, d] : {std::pair<const char*, cv::Mat*>{"BM", &s.dispBM}, {"SGBM", &s.dispSGBM}}) {
        std::vector<float> v = validValues(*d);
        std::printf("%-6s disparity range %.1f .. %.1f px, median %.1f px\n", name, *std::min_element(v.begin(), v.end()),
                    *std::max_element(v.begin(), v.end()), percentile(v, 50));
    }
    score("BM", s.dispBM, gt);
    score("SGBM", s.dispSGBM, gt);

    auto half = [](const cv::Mat& m) {
        cv::Mat r;
        cv::resize(m, r, cv::Size(), 0.5, 0.5, cv::INTER_NEAREST);
        return r;
    };
    ex5::show("Disparity StereoBM", half(colourDisparity(s.dispBM, nd)), "task2_disparity_bm.png", args.headless);
    ex5::show("Disparity StereoSGBM", half(colourDisparity(s.dispSGBM, nd)), "task2_disparity_sgbm.png", args.headless);
    if (!gt.empty()) ex5::save("task2_disparity_gt.png", half(colourDisparity(gt, nd)));

    // --- 3. depth
    s.depth = depthMap(s.dispSGBM, focal, baseline);
    s.unit = focal > 0 && baseline > 0 ? "mm" : "(relative, 1/d)";
    std::vector<float> v = validValues(s.depth);
    std::printf("depth (SGBM) %s: near %.4g, median %.4g, far %.4g\n", s.unit.c_str(), percentile(v, 1),
                percentile(v, 50), percentile(v, 99));
    ex5::show("Depth (SGBM)", half(colourDepth(s.depth)), "task2_depth_sgbm.png", args.headless);

    if (args.headless) return 0;

    // Interactive: StereoBM parameters on trackbars (learnopencv), click to read disparity / depth
    cv::createTrackbar("numDisparities", WIN, nullptr, 20, update, &s);
    cv::setTrackbarPos("numDisparities", WIN, nd / 16);
    cv::createTrackbar("blockSize", WIN, nullptr, 25, update, &s);
    cv::setTrackbarPos("blockSize", WIN, 5);
    cv::createTrackbar("uniquenessRatio", WIN, nullptr, 100, update, &s);
    cv::setTrackbarPos("uniquenessRatio", WIN, 15);
    cv::createTrackbar("speckleWindowSize", WIN, nullptr, 50, update, &s);
    cv::createTrackbar("speckleRange", WIN, nullptr, 100, update, &s);
    cv::createTrackbar("textureThreshold", WIN, nullptr, 100, update, &s);
    cv::setTrackbarPos("textureThreshold", WIN, 10);
    cv::setMouseCallback(WIN, onMouse, &s);
    cv::setMouseCallback("Depth (SGBM)", onMouse, &s);
    update(0, &s);
    std::printf("move the trackbars, click a pixel, press any key to exit\n");
    cv::waitKey(0);
    return 0;
}
