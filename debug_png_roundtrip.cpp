#include "reverse_image/invert.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <cstdio>

int main() {
    cv::setNumThreads(1);
    cv::Mat img = cv::imread("Test.jpg", cv::IMREAD_COLOR);
    if (img.empty()) { std::fprintf(stderr, "fail load\n"); return 1; }

    cv::Mat mid, dst;
    reverse_image::invert<true, true>(img, mid);
    cv::imwrite("Test_180_rt.png", mid);

    cv::Mat loaded = cv::imread("Test_180_rt.png", cv::IMREAD_COLOR);
    if (loaded.empty()) { std::fprintf(stderr, "fail load png\n"); return 1; }
    std::printf("loaded step=%zu cont=%d size=%dx%d\n",
                loaded.step[0], loaded.isContinuous(), loaded.cols, loaded.rows);

    reverse_image::invert<true, true>(loaded, dst);

    bool ok = true;
    for (int y = 0; y < img.rows && ok; ++y) {
        for (int x = 0; x < img.cols; ++x) {
            if (img.at<cv::Vec3b>(y, x) != dst.at<cv::Vec3b>(y, x)) {
                std::printf("mismatch @ y=%d x=%d  expected=(%d,%d,%d) got=(%d,%d,%d)\n",
                            y, x,
                            img.at<cv::Vec3b>(y,x)[0], img.at<cv::Vec3b>(y,x)[1], img.at<cv::Vec3b>(y,x)[2],
                            dst.at<cv::Vec3b>(y,x)[0], dst.at<cv::Vec3b>(y,x)[1], dst.at<cv::Vec3b>(y,x)[2]);
                ok = false; break;
            }
        }
    }
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
