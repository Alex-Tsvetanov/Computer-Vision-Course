// Task 1.2: support vector machines for non-linearly separable data, with five kernels.
//
// https://docs.opencv.org/4.8.0/d0/dcc/tutorial_non_linear_svms.html
// Two classes of 100 random points each; 90% of each class is linearly separable (x < 0.4*W or x > 0.6*W),
// the other 10% are mixed in the middle strip. One C-SVC is trained per kernel (LINEAR, RBF, SIGMOID, CHI2, INTER)
// and its decision regions are drawn: dark green = class 1, dark blue = class 2, support vectors = gray rings.
//
// Differences from the tutorial (same as task1_2_svm_nonlinear.py):
//   * the random data comes from cv::randu with cv::setRNGSeed(100), so Python and C++ get the same points;
//   * the coordinates are divided by 512 before training (features in [0, 1]);
//   * C = 10 for every kernel (--C to change it); gamma/coef0 per kernel below.
#include <cctype>
#include <cstdio>

#include <opencv2/ml.hpp>

#include "common.hpp"

namespace {

const int NTRAINING_SAMPLES = 100;     // Number of training samples per class
const float FRAC_LINEAR_SEP = 0.9f;    // Fraction of samples which compose the linear separable part
const int WIDTH = 512, HEIGHT = 512;

struct Kernel {
    const char* name;
    int type;
    double gamma, coef0;
};
const Kernel KERNELS[] = {
    {"LINEAR", cv::ml::SVM::LINEAR, 1, 0}, {"RBF", cv::ml::SVM::RBF, 10, 0},  {"SIGMOID", cv::ml::SVM::SIGMOID, 1, -1},
    {"CHI2", cv::ml::SVM::CHI2, 10, 0},    {"INTER", cv::ml::SVM::INTER, 1, 0},
};

}  // namespace

int main(int argc, char** argv) {
    ex5::Args args(argc, argv, "");
    const double C = args.getDouble("C", 10);

    // Data for visual representation
    cv::Mat trainData(2 * NTRAINING_SAMPLES, 2, CV_32F);
    cv::Mat labels(2 * NTRAINING_SAMPLES, 1, CV_32S);
    cv::setRNGSeed(100);  // Random value generation class

    // Set up the linearly separable part of the training data
    int nLinearSamples = static_cast<int>(FRAC_LINEAR_SEP * NTRAINING_SAMPLES);
    // Generate random points for the class 1
    cv::Mat trainClass = trainData.rowRange(0, nLinearSamples);
    cv::Mat c = trainClass.colRange(0, 1);  // The x coordinate of the points is in [0, 0.4)
    cv::randu(c, cv::Scalar(0), cv::Scalar(0.4 * WIDTH));
    c = trainClass.colRange(1, 2);  // The y coordinate of the points is in [0, 1)
    cv::randu(c, cv::Scalar(0), cv::Scalar(HEIGHT));
    // Generate random points for the class 2
    trainClass = trainData.rowRange(2 * NTRAINING_SAMPLES - nLinearSamples, 2 * NTRAINING_SAMPLES);
    c = trainClass.colRange(0, 1);  // The x coordinate of the points is in [0.6, 1]
    cv::randu(c, cv::Scalar(0.6 * WIDTH), cv::Scalar(WIDTH));
    c = trainClass.colRange(1, 2);  // The y coordinate of the points is in [0, 1)
    cv::randu(c, cv::Scalar(0), cv::Scalar(HEIGHT));
    // Set up the non-linearly separable part of the training data
    trainClass = trainData.rowRange(nLinearSamples, 2 * NTRAINING_SAMPLES - nLinearSamples);
    c = trainClass.colRange(0, 1);  // The x coordinate of the points is in [0.4, 0.6)
    cv::randu(c, cv::Scalar(0.4 * WIDTH), cv::Scalar(0.6 * WIDTH));
    c = trainClass.colRange(1, 2);  // The y coordinate of the points is in [0, 1)
    cv::randu(c, cv::Scalar(0), cv::Scalar(HEIGHT));

    // Set up the labels for the classes
    labels.rowRange(0, NTRAINING_SAMPLES).setTo(1);                      // Class 1
    labels.rowRange(NTRAINING_SAMPLES, 2 * NTRAINING_SAMPLES).setTo(2);  // Class 2

    cv::Mat X = trainData / WIDTH;
    cv::Mat grid(WIDTH * HEIGHT, 2, CV_32F);
    for (int i = 0; i < HEIGHT; i++)
        for (int j = 0; j < WIDTH; j++) {
            grid.at<float>(i * WIDTH + j, 0) = static_cast<float>(j) / WIDTH;
            grid.at<float>(i * WIDTH + j, 1) = static_cast<float>(i) / WIDTH;
        }

    std::printf("%-8s %5s %5s %5s %4s %10s\n", "kernel", "C", "gamma", "coef0", "SVs", "train acc.");
    for (const Kernel& k : KERNELS) {
        // Train the SVM
        cv::Ptr<cv::ml::SVM> svm = cv::ml::SVM::create();
        svm->setType(cv::ml::SVM::C_SVC);
        svm->setKernel(k.type);
        svm->setC(C);
        svm->setGamma(k.gamma);
        svm->setCoef0(k.coef0);
        svm->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER, static_cast<int>(1e7), 1e-6));
        svm->train(X, cv::ml::ROW_SAMPLE, labels);

        cv::Mat pred;
        svm->predict(X, pred);
        int correct = 0;
        for (int i = 0; i < X.rows; i++) correct += static_cast<int>(pred.at<float>(i)) == labels.at<int>(i);
        double accuracy = static_cast<double>(correct) / X.rows;

        // Show the decision regions
        cv::Mat I = cv::Mat::zeros(HEIGHT, WIDTH, CV_8UC3);
        svm->predict(grid, pred);
        for (int i = 0; i < HEIGHT; i++)
            for (int j = 0; j < WIDTH; j++) {
                float response = pred.at<float>(i * WIDTH + j);
                if (response == 1)
                    I.at<cv::Vec3b>(i, j) = cv::Vec3b(0, 100, 0);
                else if (response == 2)
                    I.at<cv::Vec3b>(i, j) = cv::Vec3b(100, 0, 0);
            }

        // Show the training data
        for (int i = 0; i < trainData.rows; i++) {
            cv::Point p(static_cast<int>(trainData.at<float>(i, 0)), static_cast<int>(trainData.at<float>(i, 1)));
            cv::Scalar color = labels.at<int>(i) == 1 ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 0, 0);
            cv::circle(I, p, 3, color, -1);
        }

        // Show support vectors (LINEAR keeps a single compressed vector, so ask for the uncompressed ones)
        cv::Mat sv = k.type == cv::ml::SVM::LINEAR ? svm->getUncompressedSupportVectors() : svm->getSupportVectors();
        sv = sv * WIDTH;
        for (int i = 0; i < sv.rows; i++) {
            const float* v = sv.ptr<float>(i);
            cv::circle(I, cv::Point(static_cast<int>(v[0]), static_cast<int>(v[1])), 6, cv::Scalar(128, 128, 128), 2);
        }

        char text[128];
        std::snprintf(text, sizeof text, "%s  train acc. %.1f%%  SVs %d", k.name, accuracy * 100, sv.rows);
        cv::putText(I, text, cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2,
                    cv::LINE_AA);
        std::printf("%-8s %5g %5g %5g %4d %9.1f%%\n", k.name, C, k.gamma, k.coef0, sv.rows, accuracy * 100);
        std::string lower = k.name;
        for (char& ch : lower) ch = static_cast<char>(std::tolower(ch));
        ex5::show(std::string("SVM for Non-Linear Training Data (") + k.name + ")", I, "task1_2_svm_" + lower + ".png",
                  args.headless);
    }

    if (!args.headless) cv::waitKey(0);
    return 0;
}
