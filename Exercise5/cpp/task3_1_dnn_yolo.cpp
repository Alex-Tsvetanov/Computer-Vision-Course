// Task 3.1b: object detection with YOLO in the OpenCV dnn module.
//
// Following https://docs.opencv.org/4.8.0/da/d9d/tutorial_dnn_yolo.html and samples/dnn/object_detection.cpp:
//   image -> cv::dnn::blobFromImage (416x416, scale 1/255, RGB) -> YOLOv4-tiny (Darknet, 80 COCO classes)
//         -> boxes with confidence >= --conf -> non-maximum suppression (cv::dnn::NMSBoxes, --nms) -> boxes + labels
// Model files (models/, gitignored): run py/download_models.sh first.
#include <cstdio>
#include <fstream>
#include <numeric>

#include <opencv2/dnn.hpp>

#include "common.hpp"

int main(int argc, char** argv) {
    ex5::Args args(argc, argv, "messi5.jpg");
    const float confThreshold = static_cast<float>(args.getDouble("conf", 0.5));
    const float nmsThreshold = static_cast<float>(args.getDouble("nms", 0.4));

    std::vector<std::string> classes;
    std::ifstream ifs(ex5::modelPath("object_detection_classes_yolov4.txt"));
    std::string line;
    while (std::getline(ifs, line)) classes.push_back(line);

    cv::dnn::Net net =
        cv::dnn::readNetFromDarknet(ex5::modelPath("yolov4-tiny.cfg"), ex5::modelPath("yolov4-tiny.weights"));
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    std::vector<std::string> outNames = net.getUnconnectedOutLayersNames();

    cv::Mat frame = ex5::load(args.image);
    const std::string name = ex5::stem(args.image);

    // Create a 4D blob from a frame and run the model
    cv::Mat blob = cv::dnn::blobFromImage(frame, 1 / 255.0, cv::Size(416, 416), cv::Scalar(), true, false);
    net.setInput(blob);
    std::vector<cv::Mat> outs;
    net.forward(outs, outNames);

    // Each output row: center x, center y, width, height (relative), objectness, 80 class scores
    std::vector<int> classIds;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;
    for (const cv::Mat& out : outs) {
        for (int j = 0; j < out.rows; ++j) {
            const float* data = out.ptr<float>(j);
            cv::Mat scores = out.row(j).colRange(5, out.cols);
            cv::Point classIdPoint;
            double confidence;
            cv::minMaxLoc(scores, nullptr, &confidence, nullptr, &classIdPoint);
            if (confidence >= confThreshold) {
                int centerX = static_cast<int>(data[0] * frame.cols);
                int centerY = static_cast<int>(data[1] * frame.rows);
                int width = static_cast<int>(data[2] * frame.cols);
                int height = static_cast<int>(data[3] * frame.rows);
                int left = static_cast<int>(centerX - width / 2.0);
                int top = static_cast<int>(centerY - height / 2.0);
                classIds.push_back(classIdPoint.x);
                confidences.push_back(static_cast<float>(confidence));
                boxes.emplace_back(left, top, width, height);
            }
        }
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);
    std::stable_sort(indices.begin(), indices.end(), [&](int a, int b) { return confidences[a] > confidences[b]; });

    std::vector<double> layersTimes;
    double ms = net.getPerfProfile(layersTimes) * 1000.0 / cv::getTickFrequency();
    std::printf("%s: inference %.1f ms, %zu candidate boxes, %zu after NMS\n", name.c_str(), ms, boxes.size(),
                indices.size());
    cv::Mat out = frame.clone();
    for (int i : indices) {
        cv::Rect box = boxes[i];
        std::string label = cv::format("%s: %.2f", classes[classIds[i]].c_str(), confidences[i]);
        std::printf("  %-22s box x=%d y=%d w=%d h=%d\n", label.c_str(), box.x, box.y, box.width, box.height);
        cv::rectangle(out, box, cv::Scalar(0, 255, 0), 2);
        int baseLine;
        cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
        int top = std::max(box.y, labelSize.height);
        cv::rectangle(out, cv::Point(box.x, top - labelSize.height), cv::Point(box.x + labelSize.width, top + baseLine),
                      cv::Scalar::all(255), cv::FILLED);
        cv::putText(out, label, cv::Point(box.x, top), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(), 1, cv::LINE_AA);
    }
    cv::putText(out, cv::format("Inference time: %.0f ms", ms), cv::Point(10, frame.rows - 10),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1, cv::LINE_AA);

    ex5::show("YOLO object detection", out, "task3_1_yolo_" + name + ".png", args.headless);
    if (!args.headless) cv::waitKey(0);
    return 0;
}
