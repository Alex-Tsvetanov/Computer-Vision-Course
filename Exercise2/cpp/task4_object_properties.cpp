// Task 4 (independent): find and count the objects in an image and measure each one.
//
//   input -> grayscale -> threshold -> external contours -> per-object properties
//
// For every object (contour properties tutorial, d1/d32/tutorial_py_contour_properties):
//   center              (cx, cy) from the image moments, m10/m00 and m01/m00
//   aspect ratio        bounding rect width / height
//   extent              contour area / bounding rect area
//   solidity            contour area / convex hull area
//   equivalent diameter diameter of the circle with the same area, sqrt(4 * area / pi)
//   orientation         angle of the fitted ellipse (needs at least 5 contour points)
//   mean intensity      mean gray level of the object's own pixels (holes excluded)
//
// Options (same as task4_object_properties.py):
//   --thresh N     binarization threshold, 0 = Otsu (default 10)
//   --invert       objects are darker than the background
//   --min-area A   ignore smaller contours (default 50 px)
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>

#include "common.hpp"

namespace {

struct Object {
    int id;
    double cx, cy, area, aspect_ratio, extent, solidity, equivalent_diameter, orientation, mean_intensity;
};

Object objectProperties(const std::vector<cv::Point>& cnt, const cv::Mat& gray, const cv::Mat& binary) {
    Object o{};
    cv::Moments m = cv::moments(cnt);
    o.cx = m.m10 / m.m00;
    o.cy = m.m01 / m.m00;

    o.area = cv::contourArea(cnt);
    cv::Rect r = cv::boundingRect(cnt);
    std::vector<cv::Point> hull;
    cv::convexHull(cnt, hull);
    o.aspect_ratio = static_cast<double>(r.width) / r.height;
    o.extent = o.area / (static_cast<double>(r.width) * r.height);
    o.solidity = o.area / cv::contourArea(hull);
    o.equivalent_diameter = std::sqrt(4 * o.area / CV_PI);
    o.orientation = cnt.size() >= 5 ? cv::fitEllipse(cnt).angle : std::numeric_limits<double>::quiet_NaN();

    // The filled contour also covers holes (a ring, a frame); keep only the object's pixels
    cv::Mat mask = cv::Mat::zeros(gray.size(), CV_8U);
    cv::drawContours(mask, std::vector<std::vector<cv::Point>>{cnt}, 0, cv::Scalar(255), cv::FILLED);
    cv::bitwise_and(mask, binary, mask);
    o.mean_intensity = cv::mean(gray, mask)[0];
    return o;
}

void putLabel(cv::Mat& img, const std::string& text, cv::Point org) {
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 3, cv::LINE_AA);
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
}

}  // namespace

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "detect_blob.png", {"invert"});
    const int thresh = args.getInt("thresh", 10);
    const bool invert = args.has("invert");
    const double min_area = args.getDouble("min-area", 50);

    cv::Mat src = ex2::load(args.image), gray, binary;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    int flags = invert ? cv::THRESH_BINARY_INV : cv::THRESH_BINARY;
    if (thresh == 0) flags |= cv::THRESH_OTSU;
    double t = cv::threshold(gray, binary, thresh, 255, flags);

    std::vector<std::vector<cv::Point>> all, contours;
    cv::findContours(binary, all, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    for (const auto& c : all)
        if (cv::contourArea(c) >= min_area) contours.push_back(c);
    // number the objects top-to-bottom, then left-to-right
    std::stable_sort(contours.begin(), contours.end(), [](const auto& a, const auto& b) {
        cv::Rect ra = cv::boundingRect(a), rb = cv::boundingRect(b);
        return ra.y != rb.y ? ra.y < rb.y : ra.x < rb.x;
    });

    std::vector<Object> objects;
    for (size_t i = 0; i < contours.size(); ++i) {
        objects.push_back(objectProperties(contours[i], gray, binary));
        objects.back().id = static_cast<int>(i) + 1;
    }

    const std::string name = ex2::stem(args.image);
    std::printf("%s: threshold %.0f, %zu objects\n", name.c_str(), t, objects.size());
    std::printf("%3s %7s %7s %8s %7s %7s %7s %8s %8s %7s\n", "id", "cx", "cy", "area", "aspect", "extent", "solid.",
                "eq.diam", "orient.", "mean");
    for (const Object& o : objects)
        std::printf("%3d %7.1f %7.1f %8.0f %7.2f %7.2f %7.2f %8.1f %8.1f %7.1f\n", o.id, o.cx, o.cy, o.area,
                    o.aspect_ratio, o.extent, o.solidity, o.equivalent_diameter, o.orientation, o.mean_intensity);

    std::ofstream csv(ex2::savePath("task4_" + name + "_objects.csv"));
    csv << "id,cx,cy,area,aspect_ratio,extent,solidity,equivalent_diameter,orientation,mean_intensity\n";
    char line[256];
    for (const Object& o : objects) {
        std::snprintf(line, sizeof line, "%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", o.id, o.cx, o.cy, o.area,
                      o.aspect_ratio, o.extent, o.solidity, o.equivalent_diameter, o.orientation, o.mean_intensity);
        csv << line;
    }
    std::cout << "saved output/task4_" << name << "_objects.csv\n";

    cv::Mat annotated = src.clone();
    cv::drawContours(annotated, contours, -1, cv::Scalar(0, 0, 255), 2);
    for (size_t i = 0; i < objects.size(); ++i) {
        const Object& o = objects[i];
        cv::Point center(cvRound(o.cx), cvRound(o.cy));
        cv::circle(annotated, center, 3, cv::Scalar(255, 0, 0), -1);
        if (!std::isnan(o.orientation)) {
            // the fitted ellipse's major axis; fitEllipse measures the angle of its first axis from the x axis
            cv::RotatedRect e = cv::fitEllipse(contours[i]);
            double angle = e.angle;
            if (e.size.width < e.size.height) angle += 90;
            double r = std::min(std::max(e.size.width, e.size.height) / 2.0, 40.0);
            double dx = r * std::cos(angle * CV_PI / 180), dy = r * std::sin(angle * CV_PI / 180);
            cv::line(annotated, cv::Point(cvRound(o.cx - dx), cvRound(o.cy - dy)),
                     cv::Point(cvRound(o.cx + dx), cvRound(o.cy + dy)), cv::Scalar(255, 0, 0), 1, cv::LINE_AA);
        }
        putLabel(annotated, std::to_string(o.id), center + cv::Point(5, -5));
    }
    cv::putText(annotated, std::to_string(objects.size()) + " objects", cv::Point(10, annotated.rows - 10),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);

    ex2::save("task4_" + name + "_binary.png", binary);
    ex2::show("Objects", annotated, "task4_" + name + "_objects.png", args.headless);
    if (!args.headless) cv::waitKey(0);
    return 0;
}
