// Task 1.1: support vector machine on linearly separable data.
//
// https://docs.opencv.org/4.8.0/d1/d73/tutorial_introduction_to_svm.html
// Four 2-D training points with labels 1 / -1, a linear C-SVC, and the decision regions over a 512x512 image:
// green = class 1, blue = class -1; training points black (1) / white (-1); support vectors gray rings.
#include <cstdio>

#include <opencv2/ml.hpp>

#include "common.hpp"

int main(int argc, char** argv) {
    ex5::Args args(argc, argv, "");

    // Set up training data
    int labels[4] = {1, -1, -1, -1};
    float trainingData[4][2] = {{501, 10}, {255, 10}, {501, 255}, {10, 501}};
    cv::Mat trainingDataMat(4, 2, CV_32F, trainingData);
    cv::Mat labelsMat(4, 1, CV_32SC1, labels);

    // Train the SVM
    cv::Ptr<cv::ml::SVM> svm = cv::ml::SVM::create();
    svm->setType(cv::ml::SVM::C_SVC);
    svm->setKernel(cv::ml::SVM::LINEAR);
    svm->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER, 100, 1e-6));
    svm->train(trainingDataMat, cv::ml::ROW_SAMPLE, labelsMat);

    // Data for visual representation
    const int width = 512, height = 512;
    cv::Mat image = cv::Mat::zeros(height, width, CV_8UC3);

    // Show the decision regions given by the SVM
    const cv::Vec3b green(0, 255, 0), blue(255, 0, 0);
    int class1 = 0;
    for (int i = 0; i < image.rows; i++) {
        for (int j = 0; j < image.cols; j++) {
            cv::Mat sampleMat = (cv::Mat_<float>(1, 2) << j, i);
            float response = svm->predict(sampleMat);
            if (response == 1) {
                image.at<cv::Vec3b>(i, j) = green;
                ++class1;
            } else if (response == -1) {
                image.at<cv::Vec3b>(i, j) = blue;
            }
        }
    }

    // Show the training data
    int thickness = -1;
    cv::circle(image, cv::Point(501, 10), 5, cv::Scalar(0, 0, 0), thickness);
    cv::circle(image, cv::Point(255, 10), 5, cv::Scalar(255, 255, 255), thickness);
    cv::circle(image, cv::Point(501, 255), 5, cv::Scalar(255, 255, 255), thickness);
    cv::circle(image, cv::Point(10, 501), 5, cv::Scalar(255, 255, 255), thickness);

    // Show support vectors
    thickness = 2;
    cv::Mat sv = svm->getUncompressedSupportVectors();
    std::printf("%d support vectors: ", sv.rows);
    for (int i = 0; i < sv.rows; i++) {
        const float* v = sv.ptr<float>(i);
        cv::circle(image, cv::Point(static_cast<int>(v[0]), static_cast<int>(v[1])), 6, cv::Scalar(128, 128, 128),
                   thickness);
        std::printf("%s(%.0f, %.0f)", i ? ", " : "", v[0], v[1]);
    }
    std::printf("\nclass 1 region: %.1f%% of the image\n", 100.0 * class1 / (width * height));

    ex5::show("SVM Simple Example", image, "task1_1_svm_linear.png", args.headless);
    if (!args.headless) cv::waitKey(0);
    return 0;
}
