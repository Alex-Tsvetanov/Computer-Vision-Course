// Task 1.3: high level stitching API (Stitcher class).
//
// https://docs.opencv.org/4.8.0/d8/d19/tutorial_stitcher.html
// Stitcher::create(mode) and stitch(images); PANORAMA mode (spherical warp, for photos turned around the
// camera centre) or SCANS mode (affine, for flat scenes such as scanned documents).
//
// Usage (same as task1_3_stitching.py):
//   task1_3_stitching                         every test set from data/: a1-a3, s1-s2, boat1-3
//   task1_3_stitching a1.png a2.png a3.png    one panorama from these images
//   task1_3_stitching --mode scans s1.jpg s2.jpg --output my_pano.jpg
#include <chrono>
#include <cstdio>

#include <opencv2/stitching.hpp>

#include "common.hpp"

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "");
    cv::Stitcher::Mode mode = args.get("mode", "panorama") == "scans" ? cv::Stitcher::SCANS : cv::Stitcher::PANORAMA;

    // opencv_extra/testdata/stitching (the boat photos are downscaled from 3888x2592 to 972x648)
    std::vector<std::pair<std::string, std::vector<std::string>>> sets;
    if (!args.positional.empty())
        sets.push_back({ex4::stem(args.positional[0]), args.positional});
    else
        sets = {{"a", {"a1.png", "a2.png", "a3.png"}},
                {"s", {"s1.jpg", "s2.jpg"}},
                {"boat", {"boat1.jpg", "boat2.jpg", "boat3.jpg"}}};

    for (const auto& [name, files] : sets) {
        std::vector<cv::Mat> imgs;
        std::string sizes;
        for (const auto& f : files) {
            imgs.push_back(ex4::load(f));
            sizes += (sizes.empty() ? "" : " ") + std::to_string(imgs.back().cols) + "x" +
                     std::to_string(imgs.back().rows);
        }
        cv::Mat pano;
        cv::Ptr<cv::Stitcher> stitcher = cv::Stitcher::create(mode);
        auto start = std::chrono::steady_clock::now();
        cv::Stitcher::Status status = stitcher->stitch(imgs, pano);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (status != cv::Stitcher::OK) {
            std::cout << name << ": can't stitch images, error code = " << static_cast<int>(status) << "\n";
            continue;
        }
        std::printf("%s: %zu images (%s) -> panorama %dx%d in %.1f s\n", name.c_str(), imgs.size(), sizes.c_str(),
                    pano.cols, pano.rows, seconds);
        std::fflush(stdout);
        ex4::show("Panorama " + name, pano, args.get("output", "task1_3_" + name + "_pano.jpg"), args.headless);
    }
    if (!args.headless) cv::waitKey();
    return 0;
}
