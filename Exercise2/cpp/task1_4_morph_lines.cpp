// Task 1.4: extract horizontal and vertical lines with morphological operations.
// https://docs.opencv.org/4.8.0/dd/dd7/tutorial_morph_lines_detection.html
// On a music sheet the horizontal lines are the staff and the vertical ones are the notes.
#include "common.hpp"

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "notes.png");
    const bool headless = args.headless;

    cv::Mat src = ex2::load(args.image);
    ex2::show("src", src, "task1_4_src.png", headless);

    // Transform source image to gray if it is not already
    cv::Mat gray;
    if (src.channels() == 3)
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    else
        gray = src;
    ex2::show("gray", gray, "task1_4_gray.png", headless);

    // Apply adaptiveThreshold at the bitwise_not of gray, notice the ~ symbol
    cv::Mat bw;
    cv::adaptiveThreshold(~gray, bw, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 15, -2);
    ex2::show("binary", bw, "task1_4_binary.png", headless);

    // Create the images that will use to extract the horizontal and vertical lines
    cv::Mat horizontal = bw.clone();
    cv::Mat vertical = bw.clone();

    // Specify size on horizontal axis
    int horizontal_size = horizontal.cols / 30;
    cv::Mat horizontalStructure = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(horizontal_size, 1));
    cv::erode(horizontal, horizontal, horizontalStructure, cv::Point(-1, -1));
    cv::dilate(horizontal, horizontal, horizontalStructure, cv::Point(-1, -1));
    ex2::show("horizontal", horizontal, "task1_4_horizontal.png", headless);

    // Specify size on vertical axis
    int vertical_size = vertical.rows / 30;
    cv::Mat verticalStructure = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vertical_size));
    cv::erode(vertical, vertical, verticalStructure, cv::Point(-1, -1));
    cv::dilate(vertical, vertical, verticalStructure, cv::Point(-1, -1));
    ex2::show("vertical", vertical, "task1_4_vertical.png", headless);

    // Inverse vertical image
    cv::bitwise_not(vertical, vertical);
    ex2::show("vertical_bit", vertical, "task1_4_vertical_bit.png", headless);

    // Extract edges and smooth image according to the logic:
    // 1. extract edges  2. dilate(edges)  3. src.copyTo(smooth)  4. blur smooth img  5. smooth.copyTo(src, edges)
    cv::Mat edges;
    cv::adaptiveThreshold(vertical, edges, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 3, -2);
    ex2::show("edges", edges, "task1_4_edges.png", headless);
    cv::Mat kernel = cv::Mat::ones(2, 2, CV_8UC1);
    cv::dilate(edges, edges, kernel);
    ex2::show("dilate", edges, "task1_4_dilate.png", headless);
    cv::Mat smooth;
    vertical.copyTo(smooth);
    cv::blur(smooth, smooth, cv::Size(2, 2));
    smooth.copyTo(vertical, edges);
    ex2::show("smooth - final", vertical, "task1_4_smooth_final.png", headless);

    if (!headless) cv::waitKey(0);
    return 0;
}
