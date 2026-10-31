// Small helpers shared by the Exercise 1 programs (C++ counterpart of cvutil.py).
//
// Every program can run in two modes:
//   * interactive (default) - windows are shown with cv::imshow, as in the tutorials;
//   * headless (--headless) - nothing is shown, results are only written to output/.
// In both modes every displayed image is also saved to output/.
#pragma once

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

namespace ex1 {

namespace fs = std::filesystem;

// Command line: [image] [--headless] [--name value ...]
struct Args {
    std::string image;
    bool headless = false;
    std::map<std::string, std::string> options;

    Args(int argc, char** argv, const std::string& defaultImage) : image(defaultImage) {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--headless") {
                headless = true;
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

    std::string get(const std::string& name, const std::string& def) const {
        auto it = options.find(name);
        return it == options.end() ? def : it->second;
    }
    int getInt(const std::string& name, int def) const {
        auto it = options.find(name);
        return it == options.end() ? def : std::stoi(it->second);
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

inline void save(const std::string& filename, const cv::Mat& img) {
    fs::create_directories(OUTPUT_DIR);
    cv::imwrite(std::string(OUTPUT_DIR) + "/" + filename, img);
    std::cout << "saved output/" << filename << "\n";
}

inline void show(const std::string& window, const cv::Mat& img, const std::string& filename, bool headless) {
    save(filename, img);
    if (!headless) cv::imshow(window, img);
}

}  // namespace ex1
