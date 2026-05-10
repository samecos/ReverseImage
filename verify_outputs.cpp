#include "reverse_image/invert.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <cstdio>
#include <cstdlib>

static bool check_equal(const cv::Mat& a, const cv::Mat& b, const char* msg) {
    if (a.size() != b.size() || a.type() != b.type()) {
        std::printf("FAIL %s: size/type mismatch\n", msg);
        return false;
    }
    for (int y = 0; y < a.rows; ++y) {
        for (int x = 0; x < a.cols; ++x) {
            const cv::Vec3b& pa = a.at<cv::Vec3b>(y, x);
            const cv::Vec3b& pb = b.at<cv::Vec3b>(y, x);
            if (pa != pb) {
                std::printf("FAIL %s: first mismatch @ y=%d x=%d  a=(%d,%d,%d) b=(%d,%d,%d)\n",
                            msg, y, x, pa[0], pa[1], pa[2], pb[0], pb[1], pb[2]);
                return false;
            }
        }
    }
    std::printf("PASS %s\n", msg);
    return true;
}

int main() {
    cv::setNumThreads(1);
    cv::Mat orig = cv::imread("Test.jpg", cv::IMREAD_COLOR);
    if (orig.empty()) {
        std::fprintf(stderr, "Cannot load Test.jpg\n");
        return 1;
    }
    cv::Mat id  = cv::imread("Test_identity.png", cv::IMREAD_COLOR);
    cv::Mat ud  = cv::imread("Test_ud.png", cv::IMREAD_COLOR);
    cv::Mat lr  = cv::imread("Test_lr.png", cv::IMREAD_COLOR);
    cv::Mat r180 = cv::imread("Test_180.png", cv::IMREAD_COLOR);
    cv::Mat r180ip = cv::imread("Test_180_inplace.png", cv::IMREAD_COLOR);
    if (id.empty() || ud.empty() || lr.empty() || r180.empty() || r180ip.empty()) {
        std::fprintf(stderr, "Missing output images\n");
        return 1;
    }

    bool ok = true;
    ok = check_equal(orig, id, "identity") && ok;

    cv::Mat ud2, lr2, r180_2, r180ip_2;
    reverse_image::invert<true,  false>(ud,  ud2);
    reverse_image::invert<false, true >(lr,  lr2);
    reverse_image::invert<true,  true >(r180, r180_2);
    reverse_image::invert<true,  true >(r180ip, r180ip_2);

    ok = check_equal(orig, ud2,   "ud  involution") && ok;
    ok = check_equal(orig, lr2,   "lr  involution") && ok;
    ok = check_equal(orig, r180_2, "180 involution") && ok;
    ok = check_equal(orig, r180ip_2, "180-inplace involution") && ok;
    ok = check_equal(r180, r180ip, "180 out == 180 in-place") && ok;

    std::printf(ok ? "\nAll checks PASSED\n" : "\nSome checks FAILED\n");
    return ok ? 0 : 1;
}
