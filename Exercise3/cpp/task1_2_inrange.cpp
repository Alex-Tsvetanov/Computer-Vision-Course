// Task 1.2: colour segmentation of video frames with cv::inRange in the HSV colour space.
//
// Based on https://docs.opencv.org/4.8.0/da/d97/tutorial_threshold_inRange.html
// (colour spaces: https://docs.opencv.org/4.8.0/db/d64/tutorial_js_colorspaces.html).
//
// The source is a video file, an image, or a camera index (e.g. 0). Default: ../data/smarties.avi.
// Interactive: as in the tutorial, two windows ("Video Capture", "Object Detection") and six trackbars
// Low/High H, S, V; the video loops. Press q or ESC to quit.
// Headless: every frame is segmented with the --low/--high range and with a few named colour presets.
// For frames 0, middle and last the original, the mask, the masked frame and a map of all presets are saved,
// and the area and the number of objects (connected components >= --min-area px) of each colour are printed.
//
// Options (same as task1_2_inrange.py): --low H S V (default 95 100 100), --high H S V (default 130 255 255),
// --min-area A (default 300)
#include <cstdio>
#include <set>

#include <opencv2/videoio.hpp>

#include "common.hpp"

namespace {

const int max_value_H = 360 / 2;
const int max_value = 255;
const cv::String window_capture_name = "Video Capture";
const cv::String window_detection_name = "Object Detection";
int low_H = 0, low_S = 0, low_V = 0;
int high_H = max_value_H, high_S = max_value, high_V = max_value;

void on_low_H_thresh_trackbar(int, void*) {
    low_H = std::min(high_H - 1, low_H);
    cv::setTrackbarPos("Low H", window_detection_name, low_H);
}
void on_high_H_thresh_trackbar(int, void*) {
    high_H = std::max(high_H, low_H + 1);
    cv::setTrackbarPos("High H", window_detection_name, high_H);
}
void on_low_S_thresh_trackbar(int, void*) {
    low_S = std::min(high_S - 1, low_S);
    cv::setTrackbarPos("Low S", window_detection_name, low_S);
}
void on_high_S_thresh_trackbar(int, void*) {
    high_S = std::max(high_S, low_S + 1);
    cv::setTrackbarPos("High S", window_detection_name, high_S);
}
void on_low_V_thresh_trackbar(int, void*) {
    low_V = std::min(high_V - 1, low_V);
    cv::setTrackbarPos("Low V", window_detection_name, low_V);
}
void on_high_V_thresh_trackbar(int, void*) {
    high_V = std::max(high_V, low_V + 1);
    cv::setTrackbarPos("High V", window_detection_name, high_V);
}

struct Range {
    cv::Scalar lo, hi;
};
struct Preset {
    std::string name;
    std::vector<Range> ranges;
    cv::Scalar color;
};

// Named HSV ranges (OpenCV: H 0..180, S and V 0..255); red wraps around H = 0, so it has two ranges.
const std::vector<Preset> PRESETS = {
    {"red", {{{0, 120, 120}, {4, 255, 255}}, {{165, 120, 120}, {180, 255, 255}}}, {0, 0, 255}},
    {"orange", {{{5, 150, 150}, {20, 255, 255}}}, {0, 140, 255}},
    {"green", {{{45, 100, 100}, {85, 255, 255}}}, {0, 200, 0}},
    {"blue", {{{95, 100, 100}, {130, 255, 255}}}, {255, 80, 0}},
    {"brown", {{{0, 80, 20}, {180, 255, 110}}}, {30, 60, 110}},
};

cv::Mat segment(const cv::Mat& hsv, const std::vector<Range>& ranges) {
    cv::Mat mask = cv::Mat::zeros(hsv.size(), CV_8U), m;
    for (const Range& r : ranges) {
        cv::inRange(hsv, r.lo, r.hi, m);
        mask |= m;
    }
    return mask;
}

int countObjects(const cv::Mat& mask, int minArea) {
    cv::Mat clean, labels, stats, centroids;
    cv::morphologyEx(mask, clean, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
    int n = cv::connectedComponentsWithStats(clean, labels, stats, centroids);
    int count = 0;
    for (int i = 1; i < n; ++i)
        if (stats.at<int>(i, cv::CC_STAT_AREA) >= minArea) ++count;
    return count;
}

bool isNumber(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
}

std::string resolve(const std::string& source) {
    return ex3::fs::exists(source) ? source : std::string(DATA_DIR) + "/" + source;
}

std::string fmtPercent(int count, const cv::Mat& m) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%3d / %5.1f%%", count, 100.0 * cv::countNonZero(m) / m.total());
    return buf;
}

int headless(const std::string& source, const cv::Scalar& low, const cv::Scalar& high, int minArea) {
    std::vector<cv::Mat> frames;
    std::string path = isNumber(source) ? "camera" + source : resolve(source);
    if (!isNumber(source) && cv::haveImageReader(path)) {
        frames.push_back(ex3::load(path));
    } else {
        cv::VideoCapture cap = isNumber(source) ? cv::VideoCapture(std::stoi(source)) : cv::VideoCapture(path);
        cv::Mat frame;
        while (cap.read(frame)) frames.push_back(frame.clone());
    }
    if (frames.empty()) {
        std::cerr << "Could not read frames from " << path << "\n";
        return 1;
    }
    const std::string name = ex3::stem(path);
    std::printf("%s: %zu frames %dx%d, range H %.0f-%.0f, S %.0f-%.0f, V %.0f-%.0f\n", name.c_str(), frames.size(),
                frames[0].cols, frames[0].rows, low[0], high[0], low[1], high[1], low[2], high[2]);
    std::map<std::string, int> totals;
    const int n = static_cast<int>(frames.size());
    std::set<int> samples = {0, n / 2, n - 1};
    std::printf("%5s", "frame");
    for (const Preset& p : PRESETS) std::printf(" %14s", p.name.c_str());
    std::printf("   (objects / %% of frame)\n");
    for (int i = 0; i < n; ++i) {
        const cv::Mat& frame = frames[i];
        cv::Mat hsv;
        cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
        std::vector<cv::Mat> masks;
        std::vector<int> counts;
        for (const Preset& p : PRESETS) {
            masks.push_back(segment(hsv, p.ranges));
            counts.push_back(countObjects(masks.back(), minArea));
            totals[p.name] += counts.back();
        }
        if (!samples.count(i)) continue;
        std::printf("%5d", i);
        for (size_t k = 0; k < PRESETS.size(); ++k) std::printf(" %14s", fmtPercent(counts[k], masks[k]).c_str());
        std::printf("\n");
        cv::Mat frame_threshold, masked;
        cv::inRange(hsv, low, high, frame_threshold);
        cv::bitwise_and(frame, frame, masked, frame_threshold);
        char prefix[64];
        std::snprintf(prefix, sizeof prefix, "task1_2_%s_f%03d", name.c_str(), i);
        ex3::save(std::string(prefix) + "_capture.png", frame);
        ex3::save(std::string(prefix) + "_detection.png", frame_threshold);
        ex3::save(std::string(prefix) + "_masked.png", masked);
        cv::Mat seg(frame.size(), CV_8UC3, cv::Scalar::all(255));
        for (size_t k = 0; k < PRESETS.size(); ++k) seg.setTo(PRESETS[k].color, masks[k]);
        ex3::save(std::string(prefix) + "_presets.png", seg);
    }
    std::printf("mean objects per frame: ");
    for (size_t k = 0; k < PRESETS.size(); ++k)
        std::printf("%s%s %.2f", k ? ", " : "", PRESETS[k].name.c_str(), totals[PRESETS[k].name] / double(n));
    std::printf("\n");
    return 0;
}

int interactive(const std::string& source) {
    cv::VideoCapture cap;
    cv::Mat still;
    std::string path = isNumber(source) ? "camera" + source : resolve(source);
    if (!isNumber(source) && cv::haveImageReader(path)) {
        still = ex3::load(path);
    } else {
        if (isNumber(source)) cap.open(std::stoi(source)); else cap.open(path);
        if (!cap.isOpened()) {
            std::cerr << "Could not open " << path << "\n";
            return 1;
        }
    }
    cv::namedWindow(window_capture_name);
    cv::namedWindow(window_detection_name);
    // Trackbars to set thresholds for HSV values
    cv::createTrackbar("Low H", window_detection_name, &low_H, max_value_H, on_low_H_thresh_trackbar);
    cv::createTrackbar("High H", window_detection_name, &high_H, max_value_H, on_high_H_thresh_trackbar);
    cv::createTrackbar("Low S", window_detection_name, &low_S, max_value, on_low_S_thresh_trackbar);
    cv::createTrackbar("High S", window_detection_name, &high_S, max_value, on_high_S_thresh_trackbar);
    cv::createTrackbar("Low V", window_detection_name, &low_V, max_value, on_low_V_thresh_trackbar);
    cv::createTrackbar("High V", window_detection_name, &high_V, max_value, on_high_V_thresh_trackbar);
    cv::Mat frame, frame_HSV, frame_threshold;
    while (true) {
        if (!still.empty()) {
            frame = still;
        } else {
            bool ok = cap.read(frame);
            if (!ok && !isNumber(source)) {  // end of the video: start again
                cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                ok = cap.read(frame);
            }
            if (!ok) break;
        }
        // Convert from BGR to HSV colorspace
        cv::cvtColor(frame, frame_HSV, cv::COLOR_BGR2HSV);
        // Detect the object based on HSV Range Values
        cv::inRange(frame_HSV, cv::Scalar(low_H, low_S, low_V), cv::Scalar(high_H, high_S, high_V), frame_threshold);
        cv::imshow(window_capture_name, frame);
        cv::imshow(window_detection_name, frame_threshold);
        char key = static_cast<char>(cv::waitKey(30));
        if (key == 'q' || key == 27) {
            ex3::save("task1_2_last_capture.png", frame);
            ex3::save("task1_2_last_detection.png", frame_threshold);
            break;
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    // --low and --high take three values each; pull them out before the common parser sees the rest
    std::vector<char*> rest = {argv[0]};
    int lowv[3] = {95, 100, 100}, highv[3] = {130, 255, 255};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--low" || a == "--high") && i + 3 < argc) {
            int* dst = a == "--low" ? lowv : highv;
            for (int k = 0; k < 3; ++k) dst[k] = std::stoi(argv[++i]);
        } else {
            rest.push_back(argv[i]);
        }
    }
    ex3::Args args(static_cast<int>(rest.size()), rest.data(), "smarties.avi");
    const int minArea = args.getInt("min-area", 300);
    low_H = lowv[0], low_S = lowv[1], low_V = lowv[2];
    high_H = highv[0], high_S = highv[1], high_V = highv[2];
    if (args.headless)
        return headless(args.image, cv::Scalar(low_H, low_S, low_V), cv::Scalar(high_H, high_S, high_V), minArea);
    return interactive(args.image);
}
