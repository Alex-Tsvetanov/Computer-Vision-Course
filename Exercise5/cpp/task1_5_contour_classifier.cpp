// Task 1.5 (independent): classify objects by the parameters of their contours.
//
//   training image -> threshold -> contours -> feature vectors (+ labels from the CSV) -> normalise -> SVM, KNN
//   input image    -> threshold -> contours -> feature vectors -> normalise -> predict -> annotated image + CSV
//
// The contour parameters are the ones of Exercise 2, task 4 (task4_object_properties.cpp):
//   area, length (perimeter), aspect ratio, extent, solidity, equivalent diameter, orientation, mean intensity.
//
// Three feature sets are compared:
//   raw        the eight parameters exactly as above;
//   upright    like invariant, but aspect ratio and extent from the upright cv::boundingRect (as in Exercise 2),
//              which change when the object is rotated;
//   invariant  (default) four scale-, rotation- and colour-independent shape descriptors built from them:
//                aspect ratio and extent measured in the rotated bounding rectangle (cv::minAreaRect),
//                solidity (area / convex hull area),
//                circularity = (pi * equivalent diameter / length)^2 = 4 pi area / length^2.
//
// Every feature is normalised to zero mean and unit variance (statistics of the training set). Two classifiers are
// trained on data/shapes_train.png: an RBF SVM (C and gamma chosen by cv::ml::SVM::trainAuto, 10-fold
// cross-validation) and k-nearest neighbours (k = 3). Images with a data/<name>_labels.csv file are scored.
//
// Options (same as task1_5_contour_classifier.py):
//   --train IMG    labelled training image (default shapes_train.png)
//   --thresh N     binarization threshold, 0 = Otsu (default 10)
//   --invert       objects are darker than the background
//   --min-area A   ignore smaller contours (default 50 px)
//   --features S   raw | upright | invariant: feature set for the annotated image and the CSV (default invariant)
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

#include <opencv2/ml.hpp>

#include "common.hpp"

namespace {

const std::vector<std::string> CLASSES = {"circle", "ellipse", "triangle", "square", "rectangle", "hexagon", "star"};
const std::vector<std::string> RAW = {"area",     "length",   "aspect_ratio", "extent", "solidity", "equivalent_diameter",
                                      "orientation", "mean_intensity"};
const std::vector<std::string> UPRIGHT = {"aspect_ratio", "extent", "solidity", "circularity"};
const std::vector<std::string> INVARIANT = {"rot_aspect_ratio", "rot_extent", "solidity", "circularity"};
const std::vector<std::pair<std::string, std::vector<std::string>>> FEATURE_SETS = {
    {"raw", RAW}, {"upright", UPRIGHT}, {"invariant", INVARIANT}};
const int K_NEIGHBOURS = 3;

using Contour = std::vector<cv::Point>;
using Object = std::map<std::string, double>;

// Exercise 2 task 4 properties, plus length and the rotation-invariant variants.
Object objectProperties(const Contour& cnt, const cv::Mat& gray, const cv::Mat& binary) {
    Object o;
    cv::Moments m = cv::moments(cnt);
    o["cx"] = m.m10 / m.m00;
    o["cy"] = m.m01 / m.m00;

    double area = cv::contourArea(cnt);
    double length = cv::arcLength(cnt, true);
    cv::Rect r = cv::boundingRect(cnt);
    Contour hull;
    cv::convexHull(cnt, hull);
    cv::RotatedRect rr = cv::minAreaRect(cnt);
    double equivalent_diameter = std::sqrt(4 * area / CV_PI);

    // The filled contour also covers holes (a ring, a frame); keep only the object's pixels
    cv::Mat mask = cv::Mat::zeros(gray.size(), CV_8U);
    cv::drawContours(mask, std::vector<Contour>{cnt}, 0, cv::Scalar(255), cv::FILLED);
    cv::bitwise_and(mask, binary, mask);

    o["area"] = area;
    o["length"] = length;
    o["aspect_ratio"] = static_cast<double>(r.width) / r.height;
    o["extent"] = area / (static_cast<double>(r.width) * r.height);
    o["solidity"] = area / cv::contourArea(hull);
    o["equivalent_diameter"] = equivalent_diameter;
    o["orientation"] = cnt.size() >= 5 ? cv::fitEllipse(cnt).angle : 0.0;
    o["mean_intensity"] = cv::mean(gray, mask)[0];
    o["rot_aspect_ratio"] = std::min(rr.size.width, rr.size.height) / std::max(rr.size.width, rr.size.height);
    o["rot_extent"] = area / (static_cast<double>(rr.size.width) * rr.size.height);
    o["circularity"] = std::pow(CV_PI * equivalent_diameter / length, 2);
    return o;
}

void findObjects(const cv::Mat& img, int thresh, bool invert, double minArea, std::vector<Contour>& contours,
                 std::vector<Object>& objects) {
    cv::Mat gray, binary;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    int flags = invert ? cv::THRESH_BINARY_INV : cv::THRESH_BINARY;
    if (thresh == 0) flags |= cv::THRESH_OTSU;
    cv::threshold(gray, binary, thresh, 255, flags);
    std::vector<Contour> all;
    cv::findContours(binary, all, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    contours.clear();
    for (const auto& c : all)
        if (cv::contourArea(c) >= minArea) contours.push_back(c);
    // number the objects top-to-bottom, then left-to-right
    std::stable_sort(contours.begin(), contours.end(), [](const Contour& a, const Contour& b) {
        cv::Rect ra = cv::boundingRect(a), rb = cv::boundingRect(b);
        return ra.y != rb.y ? ra.y < rb.y : ra.x < rb.x;
    });
    objects.clear();
    for (const auto& c : contours) objects.push_back(objectProperties(c, gray, binary));
}

int classIndex(const std::string& name) {
    return static_cast<int>(std::find(CLASSES.begin(), CLASSES.end(), name) - CLASSES.begin());
}

// Ground-truth class index per contour from <image>_labels.csv (the contour containing (cx, cy)); false if no file.
bool loadLabels(const std::string& image, const std::vector<Contour>& contours, std::vector<int>& truth) {
    std::string path = ex5::fs::exists(image) ? image : std::string(DATA_DIR) + "/" + image;
    path = (ex5::fs::path(path).parent_path() / ex5::fs::path(path).stem()).string() + "_labels.csv";
    std::ifstream f(path);
    if (!f) return false;
    truth.assign(contours.size(), -1);
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string cls, x, y;
        std::getline(ss, cls, ',');
        std::getline(ss, x, ',');
        std::getline(ss, y, ',');
        cv::Point2f p(std::stof(x), std::stof(y));
        bool found = false;
        for (size_t i = 0; i < contours.size() && !found; i++)
            if (cv::pointPolygonTest(contours[i], p, false) >= 0) {
                truth[i] = classIndex(cls);
                found = true;
            }
        if (!found) std::printf("warning: no object at (%s, %s) (%s)\n", x.c_str(), y.c_str(), cls.c_str());
    }
    return true;
}

cv::Mat matrix(const std::vector<Object>& objects, const std::vector<std::string>& names) {
    cv::Mat X(static_cast<int>(objects.size()), static_cast<int>(names.size()), CV_64F);
    for (int i = 0; i < X.rows; i++)
        for (int j = 0; j < X.cols; j++) X.at<double>(i, j) = objects[i].at(names[j]);
    return X;
}

// Normalisation + SVM + KNN for one feature set.
struct Classifier {
    std::vector<std::string> names;
    std::vector<double> mean, stddev;
    cv::Ptr<cv::ml::SVM> svm;
    cv::Ptr<cv::ml::KNearest> knn;

    Classifier(const std::vector<std::string>& names_, const std::vector<Object>& objects,
               const std::vector<int>& labels)
        : names(names_) {
        cv::Mat X = matrix(objects, names);
        for (int j = 0; j < X.cols; j++) {
            cv::Scalar m, s;
            cv::meanStdDev(X.col(j), m, s);
            mean.push_back(m[0]);
            stddev.push_back(s[0]);
        }
        cv::Mat Xn = normalise(X);
        cv::Mat y(labels, true);

        svm = cv::ml::SVM::create();
        svm->setType(cv::ml::SVM::C_SVC);
        svm->setKernel(cv::ml::SVM::RBF);
        svm->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS, 1000, 1e-6));
        cv::setRNGSeed(12345);  // trainAuto shuffles the folds with the global RNG
        svm->trainAuto(cv::ml::TrainData::create(Xn, cv::ml::ROW_SAMPLE, y));

        knn = cv::ml::KNearest::create();
        knn->train(Xn, cv::ml::ROW_SAMPLE, y);
    }

    cv::Mat normalise(const cv::Mat& X) const {
        cv::Mat Xn(X.size(), CV_32F);
        for (int i = 0; i < X.rows; i++)
            for (int j = 0; j < X.cols; j++)
                Xn.at<float>(i, j) = static_cast<float>((X.at<double>(i, j) - mean[j]) / stddev[j]);
        return Xn;
    }

    void predict(const std::vector<Object>& objects, std::vector<int>& svmPred, std::vector<int>& knnPred) const {
        cv::Mat Xn = normalise(matrix(objects, names)), r1, r2;
        svm->predict(Xn, r1);
        knn->findNearest(Xn, K_NEIGHBOURS, r2);
        svmPred.clear();
        knnPred.clear();
        for (int i = 0; i < Xn.rows; i++) {
            svmPred.push_back(static_cast<int>(r1.at<float>(i)));
            knnPred.push_back(static_cast<int>(r2.at<float>(i)));
        }
    }
};

double accuracy(const std::vector<int>& pred, const std::vector<int>& truth) {
    int n = 0, ok = 0;
    for (size_t i = 0; i < pred.size(); i++)
        if (truth[i] >= 0) {
            ++n;
            ok += pred[i] == truth[i];
        }
    return static_cast<double>(ok) / n;
}

void printConfusion(const std::vector<int>& pred, const std::vector<int>& truth) {
    const int n = static_cast<int>(CLASSES.size());
    std::vector<std::vector<int>> cm(n, std::vector<int>(n, 0));
    for (size_t i = 0; i < pred.size(); i++)
        if (truth[i] >= 0) cm[truth[i]][pred[i]]++;
    std::printf("confusion matrix (rows = true class, columns = predicted):\n%10s", "");
    for (const auto& c : CLASSES) std::printf("%6s", c.substr(0, 4).c_str());
    std::printf("\n");
    for (int i = 0; i < n; i++) {
        std::printf("%10s", CLASSES[i].c_str());
        for (int v : cm[i]) std::printf("%6d", v);
        std::printf("\n");
    }
}

void putOutlined(cv::Mat& img, const std::string& text, cv::Point org, double scale) {
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), scale > 0.5 ? 4 : 3, cv::LINE_AA);
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

}  // namespace

int main(int argc, char** argv) {
    ex5::Args args(argc, argv, "shapes_test.png", {"invert"});
    const std::string trainImage = args.get("train", "shapes_train.png");
    const int thresh = args.getInt("thresh", 10);
    const bool invert = args.has("invert");
    const double minArea = args.getDouble("min-area", 50);
    const std::string featureSet = args.get("features", "invariant");

    // --- training: the generated image is always light objects on black, threshold 10
    std::vector<Contour> trainContours;
    std::vector<Object> trainObjects;
    findObjects(ex5::load(trainImage), 10, false, 50, trainContours, trainObjects);
    std::vector<int> trainLabels;
    if (!loadLabels(trainImage, trainContours, trainLabels) ||
        *std::min_element(trainLabels.begin(), trainLabels.end()) < 0) {
        std::cerr << trainImage << ": every object needs a label in the _labels.csv file\n";
        return 1;
    }
    std::printf("training: %s, %zu objects (", ex5::stem(trainImage).c_str(), trainObjects.size());
    for (size_t c = 0; c < CLASSES.size(); c++)
        std::printf("%s%d %s", c ? ", " : "", static_cast<int>(std::count(trainLabels.begin(), trainLabels.end(), c)),
                    CLASSES[c].c_str());
    std::printf(")\n");
    std::vector<Classifier> classifiers;
    const std::vector<std::string>* shownNames = nullptr;
    int selected = -1;
    for (size_t k = 0; k < FEATURE_SETS.size(); k++) {
        classifiers.emplace_back(FEATURE_SETS[k].second, trainObjects, trainLabels);
        const auto& svm = classifiers.back().svm;
        std::printf("  %-9s SVM C = %g, gamma = %g, %d support vectors; KNN k = %d\n", FEATURE_SETS[k].first.c_str(),
                    svm->getC(), svm->getGamma(), svm->getSupportVectors().rows, K_NEIGHBOURS);
        if (FEATURE_SETS[k].first == featureSet) selected = static_cast<int>(k);
    }
    if (selected < 0) {
        std::cerr << "unknown feature set " << featureSet << " (raw, upright or invariant)\n";
        return 2;
    }

    // --- classification of the input image
    cv::Mat src = ex5::load(args.image);
    const std::string name = ex5::stem(args.image);
    std::vector<Contour> contours;
    std::vector<Object> objects;
    findObjects(src, thresh, invert, minArea, contours, objects);
    std::vector<int> truth;
    const bool hasTruth = loadLabels(args.image, contours, truth);
    std::printf("\n%s: %zu objects%s\n", name.c_str(), objects.size(), hasTruth ? ", labelled" : "");

    std::vector<std::vector<int>> svmPred(classifiers.size()), knnPred(classifiers.size());
    for (size_t k = 0; k < classifiers.size(); k++) classifiers[k].predict(objects, svmPred[k], knnPred[k]);
    if (hasTruth) {
        int labelled = static_cast<int>(std::count_if(truth.begin(), truth.end(), [](int t) { return t >= 0; }));
        std::printf("accuracy on %d labelled objects:\n", labelled);
        std::printf("  %-10s %7s %7s   (on the training image: SVM, KNN)\n", "features", "SVM", "KNN");
        for (size_t k = 0; k < classifiers.size(); k++) {
            std::vector<int> trSvm, trKnn;
            classifiers[k].predict(trainObjects, trSvm, trKnn);
            std::printf("  %-10s %6.1f%% %6.1f%%   (%.1f%%, %.1f%%)\n", FEATURE_SETS[k].first.c_str(),
                        accuracy(svmPred[k], truth) * 100, accuracy(knnPred[k], truth) * 100,
                        accuracy(trSvm, trainLabels) * 100, accuracy(trKnn, trainLabels) * 100);
        }
        std::printf("%s features, SVM:\n", featureSet.c_str());
        printConfusion(svmPred[selected], truth);
    }

    const std::vector<int>& svm = svmPred[selected];
    const std::vector<int>& knn = knnPred[selected];
    static const std::vector<std::string> SHOWN_RAW = {"area", "length", "aspect_ratio", "solidity"};
    shownNames = featureSet == "invariant" ? &INVARIANT : &SHOWN_RAW;
    std::printf("\n%3s %6s %6s", "id", "cx", "cy");
    for (const auto& n : *shownNames) std::printf(" %10s", n.substr(0, 10).c_str());
    std::printf(" %10s %10s %10s\n", "SVM", "KNN", "true");
    for (size_t i = 0; i < objects.size(); i++) {
        const Object& o = objects[i];
        std::printf("%3zu %6.1f %6.1f", i + 1, o.at("cx"), o.at("cy"));
        for (const auto& n : *shownNames) std::printf(" %10.3f", o.at(n));
        std::string t = !hasTruth || truth[i] < 0 ? "-" : CLASSES[truth[i]];
        std::printf(" %10s %10s %10s\n", CLASSES[svm[i]].c_str(), CLASSES[knn[i]].c_str(), t.c_str());
    }

    std::vector<std::string> fields = {"cx", "cy"};
    fields.insert(fields.end(), RAW.begin(), RAW.end());
    fields.insert(fields.end(), {"rot_aspect_ratio", "rot_extent", "circularity"});
    std::ofstream csv(ex5::savePath("task1_5_" + name + "_objects.csv"));
    csv << "id";
    for (const auto& f : fields) csv << "," << f;
    csv << ",svm,knn,true\n";
    char buf[64];
    for (size_t i = 0; i < objects.size(); i++) {
        csv << i + 1;
        for (const auto& f : fields) {
            std::snprintf(buf, sizeof buf, ",%.4f", objects[i].at(f));
            csv << buf;
        }
        csv << "," << CLASSES[svm[i]] << "," << CLASSES[knn[i]] << ","
            << (!hasTruth || truth[i] < 0 ? "" : CLASSES[truth[i]]) << "\n";
    }
    std::cout << "saved output/task1_5_" << name << "_objects.csv\n";

    // --- annotated image: contour + SVM class; green = correct, red = wrong, yellow = no ground truth
    cv::Mat annotated = src.clone();
    int nWrong = 0;
    for (size_t i = 0; i < objects.size(); i++) {
        cv::Scalar colour;
        if (!hasTruth || truth[i] < 0) {
            colour = cv::Scalar(0, 255, 255);
        } else if (truth[i] == svm[i]) {
            colour = cv::Scalar(0, 255, 0);
        } else {
            colour = cv::Scalar(0, 0, 255);
            ++nWrong;
        }
        cv::drawContours(annotated, contours, static_cast<int>(i), colour, 2);
        std::string label = knn[i] == svm[i] ? CLASSES[svm[i]] : CLASSES[svm[i]] + "/" + CLASSES[knn[i]];
        if (hasTruth && truth[i] >= 0 && truth[i] != svm[i]) label += " (" + CLASSES[truth[i]] + ")";
        int baseline;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, &baseline);
        cv::Point org(cvRound(objects[i].at("cx") - ts.width / 2.0), cvRound(objects[i].at("cy") + ts.height / 2.0));
        putOutlined(annotated, label, org, 0.45);
    }
    std::string summary = std::to_string(objects.size()) + " objects, " + featureSet + " features, SVM";
    if (hasTruth)
        summary += ": " + std::to_string(objects.size() - nWrong) + " correct, " + std::to_string(nWrong) + " wrong";
    putOutlined(annotated, summary, cv::Point(10, annotated.rows - 10), 0.6);
    ex5::show("Classified objects", annotated, "task1_5_" + name + "_classified.png", args.headless);
    if (!args.headless) cv::waitKey(0);
    return 0;
}
