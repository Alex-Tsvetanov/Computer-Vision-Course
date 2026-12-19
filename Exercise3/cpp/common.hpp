// Small helpers shared by the Exercise 3 programs (C++ counterpart of cvutil.py).
//
// Every program can run in two modes:
//   * interactive (default) - windows are shown with cv::imshow, as in the tutorials;
//   * headless (--headless) - nothing is shown, results are only written to output/.
// In both modes every displayed image is also saved to output/.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace ex3 {

namespace fs = std::filesystem;

// Command line: [image] [--headless] [--flag] [--name value ...]
// Names listed in `flags` take no value (e.g. --invert).
struct Args {
    std::string image;
    bool headless = false;
    std::map<std::string, std::string> options;

    Args(int argc, char** argv, const std::string& defaultImage, const std::vector<std::string>& flags = {})
        : image(defaultImage) {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--headless") {
                headless = true;
            } else if (a.rfind("--", 0) == 0 && std::find(flags.begin(), flags.end(), a.substr(2)) != flags.end()) {
                options[a.substr(2)] = "1";
            } else if (a.rfind("--", 0) == 0 && i + 1 < argc) {
                options[a.substr(2)] = argv[++i];
            } else if (a.rfind("--", 0) == 0) {
                std::cerr << "missing value for " << a << "\n";
                std::exit(2);
            } else {
                image = a;
            }
        }
    }

    bool has(const std::string& name) const { return options.count(name) > 0; }
    std::string get(const std::string& name, const std::string& def) const {
        auto it = options.find(name);
        return it == options.end() ? def : it->second;
    }
    int getInt(const std::string& name, int def) const {
        auto it = options.find(name);
        return it == options.end() ? def : std::stoi(it->second);
    }
    double getDouble(const std::string& name, double def) const {
        auto it = options.find(name);
        return it == options.end() ? def : std::stod(it->second);
    }
};

inline cv::Mat load(const std::string& name, int flags = cv::IMREAD_COLOR) {
    std::string path = fs::exists(name) ? name : std::string(DATA_DIR) + "/" + name;
    cv::Mat img = cv::imread(path, flags);
    if (img.empty()) {
        std::cerr << "Could not read the image: " << path << "\n";
        std::exit(1);
    }
    return img;
}

inline std::string stem(const std::string& name) { return fs::path(name).stem().string(); }

inline std::string savePath(const std::string& filename) {
    fs::create_directories(OUTPUT_DIR);
    return std::string(OUTPUT_DIR) + "/" + filename;
}

inline void save(const std::string& filename, const cv::Mat& img) {
    cv::imwrite(savePath(filename), img);
    std::cout << "saved output/" << filename << "\n";
}

inline void show(const std::string& window, const cv::Mat& img, const std::string& filename, bool headless) {
    save(filename, img);
    if (!headless) cv::imshow(window, img);
}

// n distinct BGR colours (hues spread around the HSV circle), the same as cvutil.colors() in Python.
inline std::vector<cv::Scalar> colors(int n) {
    cv::Mat hsv(1, std::max(n, 1), CV_8UC3, cv::Scalar::all(0)), bgr;
    for (int i = 0; i < n; ++i)
        hsv.at<cv::Vec3b>(0, i) = cv::Vec3b((i * 47) % 180, 200 + (i * 31) % 56, 255 - (i * 53) % 96);
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    std::vector<cv::Scalar> out;
    for (int i = 0; i < n; ++i) {
        cv::Vec3b c = bgr.at<cv::Vec3b>(0, i);
        out.emplace_back(c[0], c[1], c[2]);
    }
    return out;
}

// Text with a white outline, readable on any background (cvutil.put_label in Python).
inline void putLabel(cv::Mat& img, const std::string& text, cv::Point org, double scale = 0.5,
                     cv::Scalar color = cv::Scalar(0, 0, 0)) {
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255), 3, cv::LINE_AA);
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, color, 1, cv::LINE_AA);
}

}  // namespace ex3
