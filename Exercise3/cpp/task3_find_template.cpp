// Task 3 (independent): find every occurrence of a template in an image.
//
// Two methods, run one after the other (--method tm | contour | both):
//
// 1. Template matching (cv::matchTemplate, TM_CCOEFF_NORMED by default) on grayscale images.
//    * multi-scale: the template is resized to every scale in --min-scale .. --max-scale (step --scale-step);
//    * every position whose score is at least --thresh is a candidate (not only the global maximum);
//    * non-maximum suppression: candidates are taken best score first, and a candidate is dropped if its box
//      overlaps an already kept box by more than --nms (intersection over union), across all scales.
// 2. Contour matching (cv::matchShapes, Hu moment invariants): the template and the image are binarized with the
//    same threshold (Otsu on the template; the object is whichever side of the threshold the template's border
//    is not), the largest outer contour of the template is compared with every outer contour of the image of at
//    least --min-area px. Contours with distance <= --shape-thresh are matches. Hu moments are invariant to
//    translation, scale and rotation, so this finds rotated copies that template matching misses.
//
// Output: a table of the matches, task3_<image>_matches.csv and annotated images
// (task3_<image>_tm.png, task3_<image>_contours.png, task3_<image>_result.png with both).
//
// Options (same as task3_find_template.py): [image] --templ T --method tm|contour|both --tm-method ccoeff|ccorr|sqdiff
//   --thresh S --min-scale A --max-scale B --scale-step C --nms O --shape-thresh D --min-area A --zoom Z
//
//   build/task3_find_template                                   letter "p" in a page of text
//   build/task3_find_template map.png --templ pin.png --thresh 0.8 --min-scale 0.6 --max-scale 1.4 \
//       --shape-thresh 0.025 --min-area 100
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>

#include "common.hpp"

namespace {

struct Candidate {
    double score;
    int x, y, w, h;
    double scale;
};

struct ContourMatch {
    double dist, cx, cy, area, scale;
    cv::Rect box;
    std::vector<cv::Point> contour;
};

std::vector<double> scalesList(double lo, double hi, double step) {
    int n = hi > lo ? static_cast<int>(std::floor((hi - lo) / step + 1e-9)) + 1 : 1;
    std::vector<double> out;
    for (int k = 0; k < n; ++k) out.push_back(lo + k * step);
    return out;
}

// Intersection over union of two boxes.
double iou(const Candidate& a, const Candidate& b) {
    int ix = std::max(0, std::min(a.x + a.w, b.x + b.w) - std::max(a.x, b.x));
    int iy = std::max(0, std::min(a.y + a.h, b.y + b.h) - std::max(a.y, b.y));
    double inter = static_cast<double>(ix) * iy;
    return inter / (static_cast<double>(a.w) * a.h + static_cast<double>(b.w) * b.h - inter);
}

// Greedy non-maximum suppression.
std::vector<Candidate> nms(std::vector<Candidate> candidates, double overlap) {
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Candidate& a, const Candidate& b) { return a.score > b.score; });  // ties keep scan order
    std::vector<Candidate> kept;
    for (const Candidate& c : candidates) {
        bool ok = true;
        for (const Candidate& k : kept)
            if (iou(c, k) > overlap) {
                ok = false;
                break;
            }
        if (ok) kept.push_back(c);
    }
    return kept;
}

std::vector<Candidate> templateMatching(const cv::Mat& gray, const cv::Mat& templ, int method, double thresh,
                                        const std::vector<double>& scales, double overlap, size_t& nCand) {
    std::vector<Candidate> candidates;
    const int tw0 = templ.cols, th0 = templ.rows;
    for (double s : scales) {
        int tw = static_cast<int>(std::floor(tw0 * s + 0.5)), th = static_cast<int>(std::floor(th0 * s + 0.5));
        if (tw < 3 || th < 3 || tw > gray.cols || th > gray.rows) continue;
        cv::Mat t;
        if (tw == tw0 && th == th0)
            t = templ;
        else
            cv::resize(templ, t, cv::Size(tw, th), 0, 0, s < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
        cv::Mat res;
        cv::matchTemplate(gray, t, res, method);
        if (method == cv::TM_SQDIFF_NORMED) res = 1 - res;  // make "higher = better" for every method
        for (int y = 0; y < res.rows; ++y)
            for (int x = 0; x < res.cols; ++x) {
                float v = res.at<float>(y, x);
                if (v >= thresh) candidates.push_back({static_cast<double>(v), x, y, tw, th, s});
            }
    }
    nCand = candidates.size();
    return nms(candidates, overlap);
}

// Binarize both with Otsu's threshold of the template; the object is the side the border is not on.
double binarize(const cv::Mat& gray, const cv::Mat& templ, bool& dark, cv::Mat& templBw, cv::Mat& grayBw) {
    cv::Mat tmp;
    double t = cv::threshold(templ, tmp, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    double sum = 0;
    int count = 0;
    for (int x = 0; x < templ.cols; ++x) sum += templ.at<uchar>(0, x) + templ.at<uchar>(templ.rows - 1, x), count += 2;
    for (int y = 0; y < templ.rows; ++y) sum += templ.at<uchar>(y, 0) + templ.at<uchar>(y, templ.cols - 1), count += 2;
    dark = sum / count > t;
    int flags = dark ? cv::THRESH_BINARY_INV : cv::THRESH_BINARY;
    cv::threshold(templ, templBw, t, 255, flags);
    cv::threshold(gray, grayBw, t, 255, flags);
    return t;
}

double areaOf(const std::vector<cv::Point>& c) { return cv::contourArea(c); }

std::vector<ContourMatch> contourMatching(const cv::Mat& gray, const cv::Mat& templ, double shapeThresh, double minArea,
                                          int& tested, double& t, bool& dark, cv::Mat& grayBw, double& templArea) {
    cv::Mat templBw;
    t = binarize(gray, templ, dark, templBw, grayBw);
    std::vector<std::vector<cv::Point>> tc, contours;
    cv::findContours(templBw, tc, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    const auto& templContour =
        *std::max_element(tc.begin(), tc.end(), [](const auto& a, const auto& b) { return areaOf(a) < areaOf(b); });
    templArea = cv::contourArea(templContour);
    cv::findContours(grayBw, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    std::vector<ContourMatch> matches;
    tested = 0;
    for (const auto& c : contours) {
        double area = cv::contourArea(c);
        if (area < minArea) continue;
        ++tested;
        double d = cv::matchShapes(templContour, c, cv::CONTOURS_MATCH_I1, 0);
        if (d <= shapeThresh) {
            cv::Moments m = cv::moments(c);
            matches.push_back({d, m.m10 / m.m00, m.m01 / m.m00, area, std::sqrt(area / templArea), cv::boundingRect(c), c});
        }
    }
    std::stable_sort(matches.begin(), matches.end(),
                     [](const ContourMatch& a, const ContourMatch& b) { return a.dist < b.dist; });
    return matches;
}

}  // namespace

int main(int argc, char** argv) {
    ex3::Args args(argc, argv, "imageTextN.png");
    const std::string templName = args.get("templ", "text_p.png");
    const std::string method = args.get("method", "both");
    const std::string tmMethod = args.get("tm-method", "ccoeff");
    const double thresh = args.getDouble("thresh", 0.8);
    const double minScale = args.getDouble("min-scale", 1.0), maxScale = args.getDouble("max-scale", 1.0);
    const double scaleStep = args.getDouble("scale-step", 0.1);
    const double overlap = args.getDouble("nms", 0.3);
    const double shapeThresh = args.getDouble("shape-thresh", 0.15);
    const double minArea = args.getDouble("min-area", 15);
    const int z = args.getInt("zoom", 1);
    const std::map<std::string, int> tmMethods = {
        {"ccoeff", cv::TM_CCOEFF_NORMED}, {"ccorr", cv::TM_CCORR_NORMED}, {"sqdiff", cv::TM_SQDIFF_NORMED}};
    if ((method != "tm" && method != "contour" && method != "both") || !tmMethods.count(tmMethod)) {
        std::cerr << "--method must be tm, contour or both; --tm-method ccoeff, ccorr or sqdiff\n";
        return 2;
    }
    const bool doTm = method == "tm" || method == "both", doContour = method == "contour" || method == "both";

    cv::Mat src = ex3::load(args.image), templSrc = ex3::load(templName), gray, templ;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(templSrc, templ, cv::COLOR_BGR2GRAY);
    const std::string name = ex3::stem(args.image);

    auto zoomed = [&](const cv::Mat& img) {
        cv::Mat out;
        if (z > 1)
            cv::resize(img, out, cv::Size(), z, z, cv::INTER_CUBIC);
        else
            out = img.clone();
        return out;
    };

    std::printf("%s (%dx%d), template %s (%dx%d)\n", name.c_str(), gray.cols, gray.rows, ex3::stem(templName).c_str(),
                templ.cols, templ.rows);
    cv::Mat tmImg = zoomed(src), ctImg = zoomed(src), both = zoomed(src);
    std::vector<std::string> rows;
    std::vector<cv::Rect> tmBoxes;
    std::vector<cv::Point2d> ctCenters;
    char buf[256];

    if (doTm) {
        std::vector<double> scales = scalesList(minScale, maxScale, scaleStep);
        size_t nCand = 0;
        std::vector<Candidate> matches =
            templateMatching(gray, templ, tmMethods.at(tmMethod), thresh, scales, overlap, nCand);
        // print top-to-bottom, left-to-right
        std::stable_sort(matches.begin(), matches.end(), [](const Candidate& a, const Candidate& b) {
            return a.y != b.y ? a.y < b.y : a.x < b.x;
        });
        std::printf("template matching (%s, score >= %g, scales", tmMethod.c_str(), thresh);
        for (double s : scales) std::printf(" %.2f", s);
        std::printf("): %zu candidates, %zu matches after NMS (IoU <= %g)\n", nCand, matches.size(), overlap);
        std::printf("  %3s %5s %5s %4s %4s %6s %7s\n", "#", "x", "y", "w", "h", "scale", "score");
        for (size_t i = 0; i < matches.size(); ++i) {
            const Candidate& m = matches[i];
            std::printf("  %3zu %5d %5d %4d %4d %6.2f %7.3f\n", i + 1, m.x, m.y, m.w, m.h, m.scale, m.score);
            std::snprintf(buf, sizeof buf, "tm,%zu,%d,%d,%d,%d,%.2f,%.4f", i + 1, m.x, m.y, m.w, m.h, m.scale, m.score);
            rows.push_back(buf);
            tmBoxes.emplace_back(m.x, m.y, m.w, m.h);
            for (cv::Mat* img : {&tmImg, &both})
                cv::rectangle(*img, cv::Point(m.x * z - 1, m.y * z - 1), cv::Point((m.x + m.w) * z, (m.y + m.h) * z),
                              cv::Scalar(0, 180, 0), z > 1 || m.h > 20 ? 2 : 1);
            if (m.h * z >= 30) {
                std::snprintf(buf, sizeof buf, "%.2f", m.score);
                ex3::putLabel(tmImg, buf, cv::Point(m.x * z, m.y * z - 4), 0.45, cv::Scalar(0, 120, 0));
            }
        }
        ex3::putLabel(tmImg, "template matching: " + std::to_string(matches.size()) + " matches",
                      cv::Point(10, tmImg.rows - 10), 0.6, cv::Scalar(0, 120, 0));
    }

    if (doContour) {
        int tested = 0;
        double t = 0, templArea = 0;
        bool dark = false;
        cv::Mat grayBw;
        std::vector<ContourMatch> matches =
            contourMatching(gray, templ, shapeThresh, minArea, tested, t, dark, grayBw, templArea);
        std::printf("contour matching (Otsu threshold of the template %.0f, %s objects, template area %.0f px, "
                    "I1 distance <= %g): %d contours of >= %g px compared, %zu matches\n",
                    t, dark ? "dark" : "light", templArea, shapeThresh, tested, minArea, matches.size());
        std::stable_sort(matches.begin(), matches.end(), [](const ContourMatch& a, const ContourMatch& b) {
            return a.box.y != b.box.y ? a.box.y < b.box.y : a.box.x < b.box.x;
        });
        std::printf("  %3s %7s %7s %7s %6s %7s\n", "#", "cx", "cy", "area", "scale", "dist.");
        for (size_t i = 0; i < matches.size(); ++i) {
            const ContourMatch& m = matches[i];
            std::printf("  %3zu %7.1f %7.1f %7.0f %6.2f %7.4f\n", i + 1, m.cx, m.cy, m.area, m.scale, m.dist);
            std::snprintf(buf, sizeof buf, "contour,%zu,%d,%d,%d,%d,%.2f,%.4f", i + 1, m.box.x, m.box.y, m.box.width,
                          m.box.height, m.scale, m.dist);
            rows.push_back(buf);
            ctCenters.emplace_back(m.cx, m.cy);
            std::vector<cv::Point> scaled;
            for (const cv::Point& p : m.contour) scaled.push_back(p * z);
            for (cv::Mat* img : {&ctImg, &both})
                cv::drawContours(*img, std::vector<std::vector<cv::Point>>{scaled}, -1, cv::Scalar(255, 0, 255),
                                 z > 1 || m.box.height > 20 ? 2 : 1, cv::LINE_AA);
            if (m.box.height * z >= 30) {
                std::snprintf(buf, sizeof buf, "%.3f", m.dist);
                ex3::putLabel(ctImg, buf, cv::Point(m.box.x * z, m.box.y * z - 4), 0.45, cv::Scalar(160, 0, 160));
            }
        }
        ex3::putLabel(ctImg, "contour matching: " + std::to_string(matches.size()) + " matches",
                      cv::Point(10, ctImg.rows - 10), 0.6, cv::Scalar(160, 0, 160));
        ex3::save("task3_" + name + "_binary.png", grayBw);
    }

    if (method == "both") {
        // a contour match is a new object unless its centroid lies in a box found by template matching
        size_t extra = 0;
        for (const cv::Point2d& c : ctCenters) {
            bool inside = false;
            for (const cv::Rect& b : tmBoxes)
                if (b.x <= c.x && c.x < b.x + b.width && b.y <= c.y && c.y < b.y + b.height) inside = true;
            if (!inside) ++extra;
        }
        size_t total = tmBoxes.size() + extra;
        std::printf("combined: %zu objects (%zu by template matching, %zu more by contour matching only)\n", total,
                    tmBoxes.size(), extra);
        ex3::putLabel(both, std::to_string(total) + " matches (green: template, magenta: contour)",
                      cv::Point(10, both.rows - 10), 0.6);
    } else {
        size_t n = method == "tm" ? tmBoxes.size() : ctCenters.size();
        ex3::putLabel(both, std::to_string(n) + " matches", cv::Point(10, both.rows - 10), 0.6);
    }
    std::fflush(stdout);

    std::ofstream csv(ex3::savePath("task3_" + name + "_matches.csv"));
    csv << "method,id,x,y,w,h,scale,score_or_distance\n";
    for (const std::string& r : rows) csv << r << "\n";
    csv.close();
    std::cout << "saved output/task3_" << name << "_matches.csv\n";

    if (doTm) ex3::show("Template matching", tmImg, "task3_" + name + "_tm.png", args.headless);
    if (doContour) ex3::show("Contour matching", ctImg, "task3_" + name + "_contours.png", args.headless);
    ex3::show("Template", templSrc, "task3_" + name + "_template.png", args.headless);
    ex3::show("Result", both, "task3_" + name + "_result.png", args.headless);
    if (!args.headless) cv::waitKey(0);
    return 0;
}
