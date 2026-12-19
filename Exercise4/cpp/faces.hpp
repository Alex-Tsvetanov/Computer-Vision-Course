// Face detection helpers shared by tasks 2.1 and 2.2: cascades and image / video / camera input
// (C++ counterpart of faces.py).
#pragma once

#include <functional>
#include <set>

#include <opencv2/objdetect.hpp>
#include <opencv2/videoio.hpp>

#include "common.hpp"

namespace ex4 {

const std::string kFaceCascade = "haarcascade_frontalface_alt.xml";
const std::string kEyesCascade = "haarcascade_eye_tree_eyeglasses.xml";

// The cascade from data/ (or a given path).
inline cv::CascadeClassifier loadCascade(const std::string& name) {
    cv::CascadeClassifier cascade;
    if (!cascade.load(dataPath(name))) {
        std::cerr << "--(!)Error loading cascade: " << name << "\n";
        std::exit(1);
    }
    return cascade;
}

// Gray, histogram-equalized frame, as the detector expects it.
inline cv::Mat prepare(const cv::Mat& frame) {
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(gray, gray);
    return gray;
}

struct Processed {
    cv::Mat shown;
    std::vector<std::pair<std::string, cv::Mat>> saved;  // suffix -> image
    std::string summary;
};

// Calls process(frame) on an image, a video or a camera (--camera N).
// An image is processed once and every returned image is saved as output/<prefix>_<name>_<suffix>.png.
// For a video or camera the shown image of each frame is written to output/<prefix>_<name>.avi and,
// unless --headless, displayed until Esc or q.
inline int run(const Args& args, const std::function<Processed(const cv::Mat&)>& process, const std::string& prefix) {
    static const std::set<std::string> kImageExt = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"};
    std::string ext = fs::path(args.image).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (!args.has("camera") && kImageExt.count(ext)) {
        std::string name = stem(args.image);
        Processed p = process(load(args.image));
        std::cout << name << ": " << p.summary << "\n";
        for (const auto& [suffix, img] : p.saved) save(prefix + "_" + name + "_" + suffix + ".png", img);
        if (!args.headless) {
            cv::imshow("Capture - Face detection", p.shown);
            cv::waitKey();
        }
        return 0;
    }

    cv::VideoCapture cap;
    std::string name;
    if (args.has("camera")) {
        cap.open(args.getInt("camera", 0));
        name = "camera" + args.get("camera", "0");
    } else {
        cap.open(dataPath(args.image));
        name = stem(args.image);
    }
    if (!cap.isOpened()) {
        std::cerr << "--(!)Error opening video capture\n";
        return 1;
    }
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0) fps = 25;
    const int max_frames = args.getInt("max-frames", 0);
    cv::VideoWriter writer;
    cv::Mat frame;
    int frames = 0;
    while (cap.read(frame) && !frame.empty()) {
        Processed p = process(frame);
        if (frames == 0) std::cout << name << ", first frame: " << p.summary << "\n";
        if (!writer.isOpened())
            writer.open(savePath(prefix + "_" + name + ".avi"), cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps,
                        p.shown.size());
        writer.write(p.shown);
        ++frames;
        if (!args.headless) {
            cv::imshow("Capture - Face detection", p.shown);
            int key = cv::waitKey(10);
            if (key == 27 || key == 'q') break;
        }
        if (max_frames && frames >= max_frames) break;
    }
    if (writer.isOpened()) {
        writer.release();
        std::cout << name << ": " << frames << " frames, saved output/" << prefix << "_" << name << ".avi\n";
    }
    return 0;
}

}  // namespace ex4
