// Task 2.2 (independent): find the faces in an image or video and anonymize them.
//
//   input -> gray + equalizeHist -> Haar cascade faces -> enlarge each box by --padding
//         -> filter only the face region (rectangle or ellipse) -> output
//
// Methods (--method):
//   gaussian        GaussianBlur of the face region, kernel --ksize (0 = about 1/2 of the face width)
//   median          medianBlur of the face region, same kernel size
//   pixelate        the region is split into --blocks x --blocks sub-blocks and every block is
//                   replaced by its own mean colour (each block is smoothed separately)
//   pixelate_blur   pixelate, then a Gaussian blur with a kernel of about one block, which hides the
//                   block edges (a smooth mosaic)
//
// For an image it saves the anonymized image and a side-by-side comparison (detections on the left,
// result on the right). For a video or a camera (--camera N) the anonymized frames are shown live
// and written to output/ as an AVI.
//
// Options (same as task2_2_face_anonymize.py):
//   --method M          gaussian, median, pixelate, pixelate_blur (default pixelate)
//   --blocks N          sub-blocks per side for pixelate (default 8)
//   --ksize K           kernel size for gaussian/median, 0 = auto (default)
//   --shape S           rect or ellipse (default rect)
//   --padding P         enlarge each face box by this fraction (default 0.1)
//   --scale-factor F    detectMultiScale scaleFactor (default 1.1)
//   --min-neighbors N   detectMultiScale minNeighbors (default 5)
//   --min-size S        smallest face in pixels (default 20)
//   --cascade F         face cascade (default haarcascade_frontalface_alt.xml)
//   --camera N, --max-frames N, --headless
#include <cmath>

#include "faces.hpp"

namespace {

struct Options {
    std::string method, shape;
    int blocks, ksize;
    double padding;
};

int odd(int n) {
    n = std::max(n, 3);
    return n % 2 == 1 ? n : n + 1;
}

// Replace every one of the blocks x blocks sub-blocks by its mean colour.
cv::Mat pixelate(const cv::Mat& roi, int blocks) {
    cv::Mat out = roi.clone();
    const int h = roi.rows, w = roi.cols;
    for (int i = 0; i < blocks; ++i)
        for (int j = 0; j < blocks; ++j) {
            int y0 = h * i / blocks, y1 = h * (i + 1) / blocks;
            int x0 = w * j / blocks, x1 = w * (j + 1) / blocks;
            if (y1 <= y0 || x1 <= x0) continue;
            cv::Mat block = out(cv::Range(y0, y1), cv::Range(x0, x1));
            cv::Scalar m = cv::mean(block);
            block.setTo(cv::Scalar(std::floor(m[0] + 0.5), std::floor(m[1] + 0.5), std::floor(m[2] + 0.5)));
        }
    return out;
}

cv::Mat anonymizeRoi(const cv::Mat& roi, const Options& o) {
    const int k = odd(o.ksize > 0 ? o.ksize : roi.cols / 2);
    cv::Mat out;
    if (o.method == "gaussian") {
        cv::GaussianBlur(roi, out, cv::Size(k, k), 0);
    } else if (o.method == "median") {
        cv::medianBlur(roi, out, k);
    } else if (o.method == "pixelate") {
        out = pixelate(roi, o.blocks);
    } else if (o.method == "pixelate_blur") {
        cv::GaussianBlur(pixelate(roi, o.blocks), out, cv::Size(odd(roi.cols / o.blocks), odd(roi.rows / o.blocks)), 0);
    } else {
        std::cerr << "unknown method: " << o.method << "\n";
        std::exit(2);
    }
    return out;
}

std::vector<cv::Rect> faceBoxes(const cv::Mat& gray, cv::CascadeClassifier& cascade, const ex4::Args& args,
                                double padding) {
    std::vector<cv::Rect> found;
    const int min_size = args.getInt("min-size", 20);
    cascade.detectMultiScale(gray, found, args.getDouble("scale-factor", 1.1), args.getInt("min-neighbors", 5), 0,
                             cv::Size(min_size, min_size));
    std::vector<cv::Rect> boxes;
    for (const cv::Rect& r : found) {
        // enlarge the box: the cascade's square covers eyes to mouth, not the forehead and chin
        int px = cvRound(r.width * padding), py = cvRound(r.height * padding);
        int x0 = std::max(r.x - px, 0), y0 = std::max(r.y - py, 0);
        int x1 = std::min(r.x + r.width + px, gray.cols), y1 = std::min(r.y + r.height + py, gray.rows);
        boxes.emplace_back(x0, y0, x1 - x0, y1 - y0);
    }
    // left to right, so the numbering is stable
    std::sort(boxes.begin(), boxes.end(),
              [](const cv::Rect& a, const cv::Rect& b) { return a.x != b.x ? a.x < b.x : a.y < b.y; });
    return boxes;
}

cv::Mat anonymize(const cv::Mat& frame, const std::vector<cv::Rect>& boxes, const Options& o) {
    cv::Mat out = frame.clone();
    for (const cv::Rect& b : boxes) {
        cv::Mat roi = out(b);
        // filter a copy, so the blur does not use the pixels around the face (as in the Python version)
        cv::Mat filtered = anonymizeRoi(roi.clone(), o);
        if (o.shape == "ellipse") {
            cv::Mat mask = cv::Mat::zeros(b.size(), CV_8U);
            cv::ellipse(mask, cv::Point(b.width / 2, b.height / 2), cv::Size(b.width / 2, b.height / 2), 0, 0, 360,
                        cv::Scalar(255), cv::FILLED);
            filtered.copyTo(roi, mask);
        } else {
            filtered.copyTo(roi);
        }
    }
    return out;
}

cv::Mat annotate(const cv::Mat& frame, const std::vector<cv::Rect>& boxes) {
    cv::Mat img = frame.clone();
    for (size_t i = 0; i < boxes.size(); ++i) {
        const cv::Rect& b = boxes[i];
        cv::rectangle(img, b.tl(), b.br(), cv::Scalar(0, 255, 0), 2);
        cv::putText(img, std::to_string(i + 1), cv::Point(b.x + 2, b.y - 4), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
    }
    return img;
}

cv::Mat& label(cv::Mat& img, const std::string& text) {
    double scale = std::max(img.cols / 1000.0, 0.6);  // readable on small and large images
    cv::Point org(10, cvRound(35 * scale));
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), cvRound(5 * scale), cv::LINE_AA);
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255), cvRound(2 * scale),
                cv::LINE_AA);
    return img;
}

}  // namespace

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "solvay_conference_1927.jpg");
    Options o;
    o.method = args.get("method", "pixelate");
    o.shape = args.get("shape", "rect");
    o.blocks = args.getInt("blocks", 8);
    o.ksize = args.getInt("ksize", 0);
    o.padding = args.getDouble("padding", 0.1);
    if (o.blocks < 1) {
        std::cerr << "--blocks must be at least 1\n";
        return 2;
    }
    cv::CascadeClassifier cascade = ex4::loadCascade(args.get("cascade", ex4::kFaceCascade));
    std::string tag = o.method + (o.method.rfind("pixelate", 0) == 0 ? std::to_string(o.blocks) : "") +
                      (o.shape == "ellipse" ? "_ellipse" : "");

    auto process = [&](const cv::Mat& frame) {
        std::vector<cv::Rect> boxes = faceBoxes(ex4::prepare(frame), cascade, args, o.padding);
        cv::Mat result = anonymize(frame, boxes, o);
        cv::Mat left = annotate(frame, boxes), right = result.clone(), side_by_side;
        label(left, std::to_string(boxes.size()) + " faces detected");
        label(right, "anonymized: " + tag);
        cv::hconcat(left, right, side_by_side);
        ex4::Processed p;
        p.shown = result;
        p.saved = {{tag, result}, {tag + "_side_by_side", side_by_side}};
        p.summary = std::to_string(boxes.size()) + " faces anonymized with " + tag;
        return p;
    };
    return ex4::run(args, process, "task2_2");
}
