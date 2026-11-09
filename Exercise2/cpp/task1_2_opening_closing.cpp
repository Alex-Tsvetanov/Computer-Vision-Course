// Task 1.2: opening, closing, morphological gradient, top hat and black hat.
// https://docs.opencv.org/4.8.0/d3/dbe/tutorial_opening_closing_hats.html
#include "common.hpp"

namespace {

cv::Mat src, dst;

int morph_elem = 0;
int morph_size = 0;
int morph_operator = 0;
const int max_operator = 4;
const int max_elem = 2;
const int max_kernel_size = 21;
const char* window_name = "Morphology Transformations Demo";
const char* OP_NAMES[] = {"opening", "closing", "gradient", "tophat", "blackhat"};

cv::Mat morphology(int op, int elem, int size) {
    // Since MORPH_X : 2,3,4,5 and 6
    cv::Mat element = cv::getStructuringElement(elem, cv::Size(2 * size + 1, 2 * size + 1), cv::Point(size, size));
    cv::Mat out;
    cv::morphologyEx(src, out, op + 2, element);
    return out;
}

void Morphology_Operations(int, void*) {
    dst = morphology(morph_operator, morph_elem, morph_size);
    cv::imshow(window_name, dst);
}

}  // namespace

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "baboon.jpg");
    const int size = args.getInt("size", 3);
    src = ex2::load(args.image);
    ex2::save("task1_2_original.png", src);

    for (int op = 0; op <= max_operator; ++op)
        ex2::save("task1_2_" + std::to_string(op) + "_" + OP_NAMES[op] + "_rect_n" + std::to_string(size) + ".png",
                  morphology(op, cv::MORPH_RECT, size));

    if (args.headless) return 0;

    cv::namedWindow(window_name, cv::WINDOW_AUTOSIZE);
    cv::createTrackbar("Operator:\n 0: Opening - 1: Closing  \n 2: Gradient - 3: Top Hat \n 4: Black Hat",
                       window_name, &morph_operator, max_operator, Morphology_Operations);
    cv::createTrackbar("Element:\n 0: Rect - 1: Cross - 2: Ellipse", window_name, &morph_elem, max_elem,
                       Morphology_Operations);
    cv::createTrackbar("Kernel size:\n 2n +1", window_name, &morph_size, max_kernel_size, Morphology_Operations);
    Morphology_Operations(0, nullptr);
    cv::waitKey(0);
    return 0;
}
