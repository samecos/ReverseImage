#include "reverse_image/invert.hpp"

#include <opencv2/core.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

int main() {
    cv::setNumThreads(1);

    // Test 1: 64x1 out-place 180 (small, triggers SIMD)
    {
        cv::Mat src(1, 64, CV_8UC3);
        for (int x = 0; x < 64; ++x) {
            src.at<cv::Vec3b>(0, x) = cv::Vec3b(
                static_cast<uint8_t>(x),
                static_cast<uint8_t>(x + 1),
                static_cast<uint8_t>(x + 2));
        }
        cv::Mat mid, dst;
        reverse_image::invert<true, true>(src, mid);
        reverse_image::invert<true, true>(mid, dst);
        bool ok = true;
        for (int x = 0; x < 64; ++x) {
            if (dst.at<cv::Vec3b>(0, x) != src.at<cv::Vec3b>(0, x)) {
                std::printf("FAIL 180-64 out-place @ x=%d\n", x);
                ok = false; break;
            }
        }
        if (ok) std::printf("PASS 180-64 out-place\n");
    }

    // Test 2: 1600x1200 out-place 180 (real size, continuous)
    {
        cv::Mat src(1200, 1600, CV_8UC3);
        for (int y = 0; y < 1200; ++y) {
            for (int x = 0; x < 1600; ++x) {
                src.at<cv::Vec3b>(y, x) = cv::Vec3b(
                    static_cast<uint8_t>((y * 1600 + x) % 256),
                    static_cast<uint8_t>((y * 1600 + x + 1) % 256),
                    static_cast<uint8_t>((y * 1600 + x + 2) % 256));
            }
        }
        cv::Mat mid, dst;
        reverse_image::invert<true, true>(src, mid);
        reverse_image::invert<true, true>(mid, dst);
        bool ok = true;
        for (int y = 0; y < 1200 && ok; ++y) {
            for (int x = 0; x < 1600; ++x) {
                if (dst.at<cv::Vec3b>(y, x) != src.at<cv::Vec3b>(y, x)) {
                    std::printf("FAIL 180-1600x1200 out-place @ y=%d x=%d\n", y, x);
                    ok = false; break;
                }
            }
        }
        if (ok) std::printf("PASS 180-1600x1200 out-place\n");
    }

    // Test 3: 1600x1200 out-place 180 via cv::flip-generated dst
    {
        cv::Mat src(1200, 1600, CV_8UC3);
        cv::randu(src, 0, 256);
        cv::Mat tmp;
        cv::flip(src, tmp, 0);  // tmp is fresh from cv::flip
        cv::Mat mid, dst;
        reverse_image::invert<true, true>(src, mid);
        reverse_image::invert<true, true>(mid, dst);
        bool ok = true;
        for (int y = 0; y < 1200 && ok; ++y) {
            for (int x = 0; x < 1600; ++x) {
                if (dst.at<cv::Vec3b>(y, x) != src.at<cv::Vec3b>(y, x)) {
                    std::printf("FAIL 180-after-cvflip out-place @ y=%d x=%d\n", y, x);
                    ok = false; break;
                }
            }
        }
        if (ok) std::printf("PASS 180-after-cvflip out-place\n");
    }

    return 0;
}
