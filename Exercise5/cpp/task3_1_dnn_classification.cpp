// Task 3.1a: image classification with a pre-trained network (GoogLeNet, Caffe) in the OpenCV dnn module.
//
// https://docs.opencv.org/4.8.0/d5/de7/tutorial_dnn_googlenet.html
//   image -> cv::dnn::blobFromImage (224x224, mean (104, 117, 123), BGR) -> GoogLeNet -> 1000 ImageNet class scores
// The five most probable classes are printed and written on the image.
// Model files (models/, gitignored): run py/download_models.sh first.
#include <cstdio>
#include <fstream>
#include <numeric>

#include <opencv2/dnn.hpp>

#include "common.hpp"

int main(int argc, char** argv) {
    ex5::Args args(argc, argv, "squirrel_cls.jpg");
    const int top = args.getInt("top", 5);

    // Read the ImageNet class names (one per line; keep the first synonym)
    std::vector<std::string> classes;
    std::ifstream ifs(ex5::modelPath("classification_classes_ILSVRC2012.txt"));
    std::string line;
    while (std::getline(ifs, line)) classes.push_back(line.substr(0, line.find(',')));

    // Read network
    cv::dnn::Net net = cv::dnn::readNetFromCaffe(ex5::modelPath("bvlc_googlenet.prototxt"),
                                                 ex5::modelPath("bvlc_googlenet.caffemodel"));
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    cv::Mat frame = ex5::load(args.image);
    const std::string name = ex5::stem(args.image);

    // Create a 4D blob from a frame and run the model
    cv::Mat blob = cv::dnn::blobFromImage(frame, 1.0, cv::Size(224, 224), cv::Scalar(104, 117, 123), false, false);
    net.setInput(blob);
    cv::Mat prob = net.forward().reshape(1, 1);

    // Get the classes with the highest scores
    std::vector<int> order(prob.cols);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prob.at<float>(a) > prob.at<float>(b); });
    order.resize(top);
    std::vector<double> layersTimes;
    double ms = net.getPerfProfile(layersTimes) * 1000.0 / cv::getTickFrequency();
    std::printf("%s: inference %.1f ms\n", name.c_str(), ms);
    for (int r = 0; r < top; r++) {
        int i = order[r];
        std::printf("  %d. %-25s (class %3d)  %5.1f%%\n", r + 1, classes[i].c_str(), i, prob.at<float>(i) * 100);
    }

    // Put efficiency information and the top classes on the image
    cv::Mat out = frame.clone();
    std::vector<std::string> lines = {cv::format("Inference time: %.0f ms", ms)};
    for (int i : order) lines.push_back(cv::format("%s: %.1f%%", classes[i].c_str(), prob.at<float>(i) * 100));
    for (size_t k = 0; k < lines.size(); k++) {
        cv::Point org(10, 25 + 25 * static_cast<int>(k));
        cv::putText(out, lines[k], org, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
        cv::putText(out, lines[k], org, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    k == 1 ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
    ex5::show("Deep learning image classification in OpenCV", out, "task3_1_classification_" + name + ".png",
              args.headless);
    if (!args.headless) cv::waitKey(0);
    return 0;
}
