// Task 1.2e: AKAZE and ORB planar tracking.
//
// https://docs.opencv.org/4.8.0/dc/d16/tutorial_akaze_tracking.html
// The object is the bounding box in the first frame. In every later frame both detectors find keypoints,
// match them to the first frame (Hamming, ratio test 0.8), fit a homography with RANSAC (2.5 px) and map the
// box with it; the box is drawn when there are at least 100 inliers. ORB gets as many features as AKAZE
// found in the first frame, as in the tutorial.
//
// Usage (same as task1_2e_akaze_tracking.py): [video] [--bb x,y,w,h] [--headless]
// Without a video, a synthetic 60-frame sequence is used: graf1.png seen by a camera that rotates, zooms
// out and tilts. Its true homography is known, so the tracked box can be compared with the true one.
#include <chrono>
#include <cstdio>
#include <sstream>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/videoio.hpp>

#include "common.hpp"

namespace {

const double akaze_thresh = 3e-4;  // AKAZE detection threshold set to locate about 1000 keypoints
const double ransac_thresh = 2.5;  // RANSAC inlier threshold
const double nn_match_ratio = 0.8; // Nearest-neighbour matching ratio
const int bb_min_inliers = 100;    // Minimal number of inliers to draw bounding box
const int stats_update_period = 10;// On-screen statistics are updated every 10 frames

const int kFrameW = 640, kFrameH = 480, kFrames = 60;

struct Stats {
    double matches = 0, inliers = 0, ratio = 0, keypoints = 0, fps = 0;
    Stats& operator+=(const Stats& o) {
        matches += o.matches; inliers += o.inliers; ratio += o.ratio; keypoints += o.keypoints; fps += o.fps;
        return *this;
    }
    Stats operator/(double n) const {
        Stats s = *this;
        s.matches /= n; s.inliers /= n; s.ratio /= n; s.keypoints /= n; s.fps /= n;
        return s;
    }
};

std::vector<cv::Point2f> Points(const std::vector<cv::KeyPoint>& keypoints) {
    std::vector<cv::Point2f> res;
    for (const auto& k : keypoints) res.push_back(k.pt);
    return res;
}

void drawBoundingBox(cv::Mat& image, const std::vector<cv::Point2f>& bb) {
    for (size_t i = 0; i < bb.size(); i++)
        cv::line(image, bb[i], bb[(i + 1) % bb.size()], cv::Scalar(0, 0, 255), 2);
}

void drawStatistics(cv::Mat& image, const Stats& stats) {
    char buf[4][64];
    std::snprintf(buf[0], 64, "Matches: %d", static_cast<int>(stats.matches));
    std::snprintf(buf[1], 64, "Inliers: %d", static_cast<int>(stats.inliers));
    std::snprintf(buf[2], 64, "Inlier ratio: %.2f", stats.ratio);
    std::snprintf(buf[3], 64, "FPS: %.2f", stats.fps);
    for (int i = 0; i < 4; ++i) {
        int y = image.rows - (4 - i) * 15 - 5;
        cv::putText(image, buf[i], cv::Point(0, y), cv::FONT_HERSHEY_PLAIN, 1, cv::Scalar(0, 0, 0), 3);
        cv::putText(image, buf[i], cv::Point(0, y), cv::FONT_HERSHEY_PLAIN, 1, cv::Scalar(0, 255, 0), 1);
    }
}

class Tracker {
public:
    Tracker(cv::Ptr<cv::Feature2D> _detector, cv::Ptr<cv::DescriptorMatcher> _matcher)
        : detector(_detector), matcher(_matcher) {}

    Stats setFirstFrame(const cv::Mat& frame, const std::vector<cv::Point2f>& bb) {
        std::vector<cv::Point> ptMask(bb.begin(), bb.end());
        first_frame = frame.clone();
        cv::Mat matMask = cv::Mat::zeros(frame.size(), CV_8UC1);
        cv::fillPoly(matMask, std::vector<std::vector<cv::Point>>{ptMask}, cv::Scalar::all(255));
        detector->detectAndCompute(first_frame, matMask, first_kp, first_desc);
        object_bb = bb;
        Stats s;
        s.keypoints = static_cast<double>(first_kp.size());
        return s;
    }

    // Returns the drawn result; new_bb is empty if no homography was found.
    cv::Mat process(const cv::Mat& frame, Stats& stats, std::vector<cv::Point2f>& new_bb) {
        auto start = std::chrono::steady_clock::now();
        std::vector<cv::KeyPoint> kp;
        cv::Mat desc;
        detector->detectAndCompute(frame, cv::noArray(), kp, desc);
        stats = Stats();
        stats.keypoints = static_cast<double>(kp.size());

        std::vector<cv::KeyPoint> matched1, matched2;
        if (!desc.empty() && kp.size() >= 2) {
            std::vector<std::vector<cv::DMatch>> matches;
            matcher->knnMatch(first_desc, desc, matches, 2);
            for (const auto& m : matches)
                if (m.size() == 2 && m[0].distance < nn_match_ratio * m[1].distance) {
                    matched1.push_back(first_kp[m[0].queryIdx]);
                    matched2.push_back(kp[m[0].trainIdx]);
                }
        }
        stats.matches = static_cast<double>(matched1.size());

        cv::Mat inlier_mask, homography;
        if (matched1.size() >= 4)
            homography = cv::findHomography(Points(matched1), Points(matched2), cv::RANSAC, ransac_thresh, inlier_mask);
        new_bb.clear();
        auto elapsed = [&] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        };
        if (matched1.size() < 4 || homography.empty()) {
            cv::Mat res;
            cv::hconcat(first_frame, frame, res);
            stats.fps = 1.0 / elapsed();
            return res;
        }

        std::vector<cv::KeyPoint> inliers1, inliers2;
        std::vector<cv::DMatch> inlier_matches;
        for (size_t i = 0; i < matched1.size(); i++)
            if (inlier_mask.at<uchar>(static_cast<int>(i))) {
                int new_i = static_cast<int>(inliers1.size());
                inliers1.push_back(matched1[i]);
                inliers2.push_back(matched2[i]);
                inlier_matches.push_back(cv::DMatch(new_i, new_i, 0));
            }
        stats.inliers = static_cast<double>(inliers1.size());
        stats.ratio = stats.inliers / stats.matches;

        cv::perspectiveTransform(object_bb, new_bb, homography);
        cv::Mat frame_with_bb = frame.clone(), res;
        if (stats.inliers >= bb_min_inliers) drawBoundingBox(frame_with_bb, new_bb);
        cv::drawMatches(first_frame, inliers1, frame_with_bb, inliers2, inlier_matches, res,
                        cv::Scalar(255, 0, 0), cv::Scalar(255, 0, 0));
        stats.fps = 1.0 / elapsed();
        return res;
    }

private:
    cv::Ptr<cv::Feature2D> detector;
    cv::Ptr<cv::DescriptorMatcher> matcher;
    cv::Mat first_frame, first_desc;
    std::vector<cv::KeyPoint> first_kp;
    std::vector<cv::Point2f> object_bb;
};

// Scene (graf1.png) -> frame t: the camera rotates by up to 25 deg, zooms out to 0.7 and tilts.
cv::Matx33d syntheticHomography(int t) {
    double s = static_cast<double>(t) / (kFrames - 1);
    double angle = 25 * s * CV_PI / 180, scale = 1 - 0.3 * s;
    double cx = 400 + 20 * s, cy = 320 - 15 * s;
    cv::Matx33d to_origin(1, 0, -cx, 0, 1, -cy, 0, 0, 1);
    cv::Matx33d rot(scale * std::cos(angle), -scale * std::sin(angle), 0,
                    scale * std::sin(angle), scale * std::cos(angle), 0, 0, 0, 1);
    cv::Matx33d tilt(1, 0, 0, 0, 1, 0, 3e-4 * s, 0, 1);
    cv::Matx33d to_frame(1, 0, kFrameW / 2.0, 0, 1, kFrameH / 2.0, 0, 0, 1);
    return to_frame * tilt * rot * to_origin;
}

std::vector<cv::Point2f> bbCorners(int x, int y, int w, int h) {
    return {cv::Point2f(x, y), cv::Point2f(x + w, y), cv::Point2f(x + w, y + h), cv::Point2f(x, y + h)};
}

}  // namespace

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "");
    const bool synthetic = args.image.empty();
    cv::VideoCapture cap;
    cv::Mat scene;
    std::string name = "synthetic";
    if (synthetic) {
        scene = ex4::load("graf1.png");
    } else {
        cap.open(ex4::dataPath(args.image));
        if (!cap.isOpened()) {
            std::cerr << "Could not open the video: " << args.image << "\n";
            return 1;
        }
        name = ex4::stem(args.image);
    }
    int t = 0;
    cv::Matx33d H;
    auto nextFrame = [&](cv::Mat& frame) {
        if (synthetic) {
            if (t >= kFrames) return false;
            H = syntheticHomography(t++);
            cv::warpPerspective(scene, frame, H, cv::Size(kFrameW, kFrameH), cv::INTER_LINEAR, cv::BORDER_CONSTANT);
            return true;
        }
        return cap.read(frame) && !frame.empty();
    };

    cv::Mat frame;
    if (!nextFrame(frame)) return 1;
    cv::Matx33d first_inv = H.inv();
    std::vector<cv::Point2f> bb;
    if (args.has("bb")) {
        int x, y, w, h;
        char c;
        std::istringstream in(args.get("bb", ""));
        in >> x >> c >> y >> c >> w >> c >> h;
        bb = bbCorners(x, y, w, h);
    } else if (!synthetic && !args.headless) {
        cv::Rect r = cv::selectROI("Select the object", frame);
        cv::destroyWindow("Select the object");
        bb = bbCorners(r.x, r.y, r.width, r.height);
    } else if (!synthetic) {
        std::cerr << "--bb x,y,w,h is needed for a video in --headless mode\n";
        return 2;
    } else {
        bb = bbCorners(200, 140, 240, 200);
    }

    cv::Ptr<cv::AKAZE> akaze = cv::AKAZE::create();
    akaze->setThreshold(akaze_thresh);
    cv::Ptr<cv::ORB> orb = cv::ORB::create();
    cv::Ptr<cv::DescriptorMatcher> matcher = cv::DescriptorMatcher::create("BruteForce-Hamming");
    Tracker akaze_tracker(akaze, matcher), orb_tracker(orb, matcher);

    Stats stats = akaze_tracker.setFirstFrame(frame, bb);
    std::cout << name << ": " << stats.keypoints << " AKAZE keypoints in the first frame's box\n";
    orb->setMaxFeatures(static_cast<int>(stats.keypoints));
    orb_tracker.setFirstFrame(frame, bb);

    Stats akaze_total, orb_total, akaze_draw_stats, orb_draw_stats;
    std::vector<double> errors[2];
    cv::VideoWriter writer;
    cv::Mat res_frame;
    int n = 0;
    for (int i = 1; nextFrame(frame); ++i) {
        Stats akaze_stats, orb_stats;
        std::vector<cv::Point2f> akaze_bb, orb_bb;
        cv::Mat akaze_res = akaze_tracker.process(frame, akaze_stats, akaze_bb);
        cv::Mat orb_res = orb_tracker.process(frame, orb_stats, orb_bb);
        akaze_total += akaze_stats;
        orb_total += orb_stats;
        ++n;
        if (synthetic) {  // compare with the true box
            std::vector<cv::Point2f> true_bb;
            cv::perspectiveTransform(bb, true_bb, cv::Mat(H * first_inv));
            const std::vector<cv::Point2f>* tracked[2] = {&akaze_bb, &orb_bb};
            for (int k = 0; k < 2; ++k) {
                if (tracked[k]->empty()) continue;
                double e = 0;
                for (int c = 0; c < 4; ++c) e += cv::norm((*tracked[k])[c] - true_bb[c]);
                errors[k].push_back(e / 4);
            }
        }
        if ((i - 1) % stats_update_period == 0) {
            akaze_draw_stats = akaze_stats;
            orb_draw_stats = orb_stats;
        }
        drawStatistics(akaze_res, akaze_draw_stats);
        drawStatistics(orb_res, orb_draw_stats);
        cv::vconcat(akaze_res, orb_res, res_frame);

        if (!writer.isOpened())
            writer.open(ex4::savePath("task1_2e_tracking_" + name + ".avi"), cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                        15, res_frame.size());
        writer.write(res_frame);
        if (i % 20 == 0) {
            char buf[16];
            std::snprintf(buf, sizeof buf, "%03d", i);
            ex4::save("task1_2e_tracking_" + name + "_" + buf + ".png", res_frame);
        }
        if (!args.headless) {
            cv::imshow("AKAZE (top) and ORB (bottom)", res_frame);
            int key = cv::waitKey(30);
            if (key == 27 || key == 'q') break;
        }
    }
    if (writer.isOpened()) {
        ex4::save("task1_2e_tracking_" + name + "_last.png", res_frame);
        writer.release();
        std::cout << "saved output/task1_2e_tracking_" << name << ".avi\n";
    }

    // FPS depends on the machine, so it is printed but not part of the comparison
    const char* titles[2] = {"AKAZE", "ORB"};
    Stats totals[2] = {akaze_total, orb_total};
    for (int k = 0; k < 2; ++k) {
        Stats avg = totals[k] / std::max(n, 1);
        std::printf("%s  frames %d  matches %.1f  inliers %.1f  inlier ratio %.2f  keypoints %.1f  fps %.0f\n",
                    titles[k], n, avg.matches, avg.inliers, avg.ratio, avg.keypoints, avg.fps);
    }
    for (int k = 0; k < 2; ++k) {
        if (errors[k].empty()) continue;
        double sum = 0, mx = 0;
        for (double e : errors[k]) { sum += e; mx = std::max(mx, e); }
        std::printf("%s  box corner error vs ground truth: mean %.2f px, max %.2f px over %zu frames\n", titles[k],
                    sum / errors[k].size(), mx, errors[k].size());
    }
    return 0;
}
