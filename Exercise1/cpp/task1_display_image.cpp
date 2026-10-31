// Task 1: load, display and save an image.
// https://docs.opencv.org/4.8.0/db/deb/tutorial_display_image.html
#include "common.hpp"

int main(int argc, char** argv) {
    ex1::Args args(argc, argv, "starry_night.jpg");

    cv::Mat img = ex1::load(args.image);
    std::cout << "loaded " << args.image << ": " << img.cols << "x" << img.rows << ", "
              << img.channels() << " channels, depth CV_8U=" << (img.depth() == CV_8U) << "\n";

    if (args.headless) {
        ex1::save("task1_starry_night.png", img);
        return 0;
    }

    cv::imshow("Display window", img);
    std::cout << "Press 's' to save the image as output/task1_starry_night.png, any other key to exit\n";
    int k = cv::waitKey(0);  // Wait for a keystroke in the window
    if (k == 's') ex1::save("task1_starry_night.png", img);
    return 0;
}
