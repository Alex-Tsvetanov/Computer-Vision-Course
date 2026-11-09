// Task 1.1: erosion and dilation.
// https://docs.opencv.org/4.8.0/db/df6/tutorial_erosion_dilatation.html
#include "common.hpp"

namespace {

cv::Mat src, erosion_dst, dilation_dst;

int erosion_elem = 0;
int erosion_size = 0;
int dilation_elem = 0;
int dilation_size = 0;
const int max_elem = 2;
const int max_kernel_size = 21;
const char* SHAPE_NAMES[] = {"rect", "cross", "ellipse"};

int morphShape(int elem) {
    if (elem == 0) return cv::MORPH_RECT;
    if (elem == 1) return cv::MORPH_CROSS;
    return cv::MORPH_ELLIPSE;
}

cv::Mat element(int elem, int size) {
    return cv::getStructuringElement(morphShape(elem), cv::Size(2 * size + 1, 2 * size + 1), cv::Point(size, size));
}

void Erosion(int, void*) {
    cv::erode(src, erosion_dst, element(erosion_elem, erosion_size));
    cv::imshow("Erosion Demo", erosion_dst);
}

void Dilation(int, void*) {
    cv::dilate(src, dilation_dst, element(dilation_elem, dilation_size));
    cv::imshow("Dilation Demo", dilation_dst);
}

}  // namespace

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "LinuxLogo.jpg");
    const int size = args.getInt("size", 3);
    src = ex2::load(args.image);
    ex2::save("task1_1_original.png", src);

    for (int shape = 0; shape <= max_elem; ++shape) {
        cv::Mat out;
        const std::string suffix = std::string(SHAPE_NAMES[shape]) + "_n" + std::to_string(size) + ".png";
        cv::erode(src, out, element(shape, size));
        ex2::save("task1_1_erosion_" + suffix, out);
        cv::dilate(src, out, element(shape, size));
        ex2::save("task1_1_dilation_" + suffix, out);
    }

    if (args.headless) return 0;

    cv::namedWindow("Erosion Demo", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Dilation Demo", cv::WINDOW_AUTOSIZE);
    cv::moveWindow("Dilation Demo", src.cols, 0);

    cv::createTrackbar("Element:\n 0: Rect \n 1: Cross \n 2: Ellipse", "Erosion Demo", &erosion_elem, max_elem, Erosion);
    cv::createTrackbar("Kernel size:\n 2n +1", "Erosion Demo", &erosion_size, max_kernel_size, Erosion);
    cv::createTrackbar("Element:\n 0: Rect \n 1: Cross \n 2: Ellipse", "Dilation Demo", &dilation_elem, max_elem, Dilation);
    cv::createTrackbar("Kernel size:\n 2n +1", "Dilation Demo", &dilation_size, max_kernel_size, Dilation);

    Erosion(0, nullptr);
    Dilation(0, nullptr);
    cv::waitKey(0);
    return 0;
}
