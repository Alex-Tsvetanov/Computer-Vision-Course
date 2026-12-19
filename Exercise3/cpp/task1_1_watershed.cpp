// Task 1.1: image segmentation with the distance transform and the watershed algorithm.
//
// Two pipelines (same as task1_1_watershed.py):
//   --method tutorial  (default, cards.png) https://docs.opencv.org/4.8.0/d2/dbd/tutorial_distance_transform.html
//                      sharpen with a Laplacian -> Otsu -> distance transform -> peaks = markers -> watershed
//   --method markers   (coins.jpg) the JS/Python watershed tutorial,
//                      https://docs.opencv.org/4.8.0/d7/d1c/tutorial_js_watershed.html
//                      Otsu -> opening -> sure background (dilate) and sure foreground (distance > 0.7 max)
//                      -> unknown region = 0 in the markers -> watershed, boundaries drawn in red
//
// The tutorials colour the segments randomly; here ex3::colors() is used so both versions match.
#include <functional>

#include "common.hpp"

using ShowFn = std::function<void(const std::string&, const cv::Mat&, const std::string&)>;

static int tutorial(const cv::Mat& input, const ShowFn& show) {
    // Change the background from white to black, since that will help later to extract
    // better results during the use of the distance transform
    cv::Mat src = input.clone();
    cv::Mat mask;
    cv::inRange(src, cv::Scalar(255, 255, 255), cv::Scalar(255, 255, 255), mask);
    src.setTo(cv::Scalar(0, 0, 0), mask);
    show("Black Background Image", src, "task1_1_tutorial_1_black_background.png");

    // Create a kernel that we will use to sharpen our image: an approximation of the second derivative
    cv::Mat kernel = (cv::Mat_<float>(3, 3) << 1, 1, 1, 1, -8, 1, 1, 1, 1);
    // do the laplacian filtering as it is; it can produce negative values, so work in CV_32F
    cv::Mat imgLaplacian;
    cv::filter2D(src, imgLaplacian, CV_32F, kernel);
    cv::Mat sharp;
    src.convertTo(sharp, CV_32F);
    cv::Mat imgResult = sharp - imgLaplacian;
    // convert back to 8bits gray scale (saturating, like np.clip in Python)
    imgResult.convertTo(imgResult, CV_8UC3);
    imgLaplacian.convertTo(imgLaplacian, CV_8UC3);
    show("New Sharped Image", imgResult, "task1_1_tutorial_2_sharpened.png");

    // Create binary image from source image
    cv::Mat bw;
    cv::cvtColor(imgResult, bw, cv::COLOR_BGR2GRAY);
    cv::threshold(bw, bw, 40, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    show("Binary Image", bw, "task1_1_tutorial_3_binary.png");

    // Perform the distance transform algorithm and normalize it for range = {0.0, 1.0}
    cv::Mat dist;
    cv::distanceTransform(bw, dist, cv::DIST_L2, 3);
    cv::normalize(dist, dist, 0, 1.0, cv::NORM_MINMAX);
    cv::Mat dist255;
    dist.convertTo(dist255, CV_8U, 255);
    show("Distance Transform Image", dist255, "task1_1_tutorial_4_distance.png");

    // Threshold to obtain the peaks; these will be the markers for the foreground objects
    cv::threshold(dist, dist, 0.4, 1.0, cv::THRESH_BINARY);
    cv::Mat kernel1 = cv::Mat::ones(3, 3, CV_8U);
    cv::dilate(dist, dist, kernel1);
    dist.convertTo(dist255, CV_8U, 255);
    show("Peaks", dist255, "task1_1_tutorial_5_peaks.png");

    // Create the CV_8U version of the distance image, needed for findContours()
    cv::Mat dist_8u;
    dist.convertTo(dist_8u, CV_8U);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(dist_8u, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    // Create the marker image for the watershed algorithm: foreground markers 1..n, background marker...
    cv::Mat markers = cv::Mat::zeros(dist.size(), CV_32S);
    for (size_t i = 0; i < contours.size(); i++)
        cv::drawContours(markers, contours, static_cast<int>(i), cv::Scalar(static_cast<int>(i) + 1), -1);
    // ... the tutorial uses 255 for the background marker, drawn as a small circle in the top left corner
    cv::circle(markers, cv::Point(5, 5), 3, cv::Scalar(255), -1);
    cv::Mat markers8u;
    markers.convertTo(markers8u, CV_8U, 10);
    show("Markers", markers8u, "task1_1_tutorial_6_markers.png");

    // Perform the watershed algorithm
    cv::watershed(imgResult, markers);
    cv::Mat mark;
    markers.convertTo(mark, CV_8U);
    cv::bitwise_not(mark, mark);
    show("Markers_v2", mark, "task1_1_tutorial_7_markers_v2.png");

    // Fill labeled objects with colors
    std::vector<cv::Scalar> colors = ex3::colors(static_cast<int>(contours.size()));
    cv::Mat dst = cv::Mat::zeros(markers.size(), CV_8UC3);
    for (int i = 0; i < markers.rows; i++) {
        for (int j = 0; j < markers.cols; j++) {
            int index = markers.at<int>(i, j);
            if (index > 0 && index <= static_cast<int>(contours.size())) {
                const cv::Scalar& c = colors[index - 1];
                dst.at<cv::Vec3b>(i, j) = cv::Vec3b(c[0], c[1], c[2]);
            }
        }
    }
    show("Final Result", dst, "task1_1_tutorial_8_result.png");
    return static_cast<int>(contours.size());
}

static int markersMethod(const cv::Mat& src, const ShowFn& show) {
    cv::Mat gray, thresh;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::threshold(gray, thresh, 0, 255, cv::THRESH_BINARY_INV + cv::THRESH_OTSU);
    show("Threshold", thresh, "task1_1_markers_1_threshold.png");

    // noise removal
    cv::Mat kernel = cv::Mat::ones(3, 3, CV_8U), opening, sureBg;
    cv::morphologyEx(thresh, opening, cv::MORPH_OPEN, kernel, cv::Point(-1, -1), 2);
    // sure background area
    cv::dilate(opening, sureBg, kernel, cv::Point(-1, -1), 3);
    show("Sure background", sureBg, "task1_1_markers_2_sure_bg.png");

    // Finding sure foreground area
    cv::Mat dist, distShow, sureFg;
    cv::distanceTransform(opening, dist, cv::DIST_L2, 5);
    cv::normalize(dist, distShow, 0, 255, cv::NORM_MINMAX, CV_8U);
    show("Distance Transform", distShow, "task1_1_markers_3_distance.png");
    double maxVal;
    cv::minMaxLoc(dist, nullptr, &maxVal);
    cv::threshold(dist, sureFg, 0.7 * maxVal, 255, cv::THRESH_BINARY);
    sureFg.convertTo(sureFg, CV_8U);
    show("Sure foreground", sureFg, "task1_1_markers_4_sure_fg.png");

    // Finding unknown region
    cv::Mat unknown;
    cv::subtract(sureBg, sureFg, unknown);
    show("Unknown", unknown, "task1_1_markers_5_unknown.png");

    // Marker labelling; add one to all labels so that the sure background is not 0, but 1
    cv::Mat markers;
    int n = cv::connectedComponents(sureFg, markers);
    markers += 1;
    // Now, mark the region of unknown with zero
    markers.setTo(0, unknown == 255);
    std::vector<cv::Scalar> colors = ex3::colors(n);
    cv::Mat vis = cv::Mat::zeros(src.size(), CV_8UC3);
    for (int k = 2; k <= n; ++k) vis.setTo(colors[k - 2], markers == k);
    vis.setTo(cv::Scalar(128, 128, 128), markers == 1);
    show("Markers", vis, "task1_1_markers_6_markers.png");

    cv::watershed(src, markers);
    cv::Mat segments = cv::Mat::zeros(src.size(), CV_8UC3);
    for (int k = 2; k <= n; ++k) segments.setTo(colors[k - 2], markers == k);
    show("Segments", segments, "task1_1_markers_7_segments.png");
    cv::Mat result = src.clone();
    result.setTo(cv::Scalar(0, 0, 255), markers == -1);
    show("Watershed", result, "task1_1_markers_8_result.png");
    return n - 1;
}

int main(int argc, char** argv) {
    ex3::Args args(argc, argv, "");
    const std::string method = args.get("method", "tutorial");
    if (method != "tutorial" && method != "markers") {
        std::cerr << "--method must be tutorial or markers\n";
        return 2;
    }
    const std::string image = !args.image.empty() ? args.image : (method == "tutorial" ? "cards.png" : "coins.jpg");
    cv::Mat src = ex3::load(image);

    ShowFn show = [&](const std::string& window, const cv::Mat& img, const std::string& filename) {
        ex3::show(window, img, filename, args.headless);
    };
    show("Source Image", src, "task1_1_" + method + "_0_source.png");
    int n = method == "tutorial" ? tutorial(src, show) : markersMethod(src, show);
    std::cout << ex3::stem(image) << ": " << n << " objects (watershed, method " << method << ")\n";
    if (!args.headless) cv::waitKey();
    return 0;
}
