#include "reverse_image/invert.hpp"

#include <opencv2/core.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

int main() {
    cv::setNumThreads(1);

    // Test 1: 64x1 out-of-place LR (triggers SIMD outplace)
    {
        cv::Mat src(1, 64, CV_8UC3);
        for (int x = 0; x < 64; ++x) {
            src.at<cv::Vec3b>(0, x) = cv::Vec3b(
                static_cast<uint8_t>(x),
                static_cast<uint8_t>(x + 1),
                static_cast<uint8_t>(x + 2));
        }
        cv::Mat mid, dst;
        reverse_image::invert<false, true>(src, mid);
        reverse_image::invert<false, true>(mid, dst);
        bool ok = true;
        for (int x = 0; x < 64; ++x) {
            if (dst.at<cv::Vec3b>(0, x) != src.at<cv::Vec3b>(0, x)) {
                std::printf("FAIL LR64 out-place @ x=%d  expected=(%d,%d,%d) got=(%d,%d,%d)\n",
                            x,
                            src.at<cv::Vec3b>(0, x)[0], src.at<cv::Vec3b>(0, x)[1], src.at<cv::Vec3b>(0, x)[2],
                            dst.at<cv::Vec3b>(0, x)[0], dst.at<cv::Vec3b>(0, x)[1], dst.at<cv::Vec3b>(0, x)[2]);
                ok = false; break;
            }
        }
        if (ok) std::printf("PASS LR64 out-place\n");
    }

    // Test 2: 64x1 in-place LR
    {
        cv::Mat work(1, 64, CV_8UC3);
        for (int x = 0; x < 64; ++x) {
            work.at<cv::Vec3b>(0, x) = cv::Vec3b(
                static_cast<uint8_t>(x),
                static_cast<uint8_t>(x + 1),
                static_cast<uint8_t>(x + 2));
        }
        reverse_image::invert<false, true>(work, work);
        reverse_image::invert<false, true>(work, work);
        bool ok = true;
        for (int x = 0; x < 64; ++x) {
            if (work.at<cv::Vec3b>(0, x)[0] != x) { ok = false; break; }
        }
        std::printf(ok ? "PASS LR64 in-place\n" : "FAIL LR64 in-place\n");
    }

    // Test 3: 64x1 in-place 180 (triggers SIMD inplace on flat array)
    {
        cv::Mat work(1, 64, CV_8UC3);
        for (int x = 0; x < 64; ++x) {
            work.at<cv::Vec3b>(0, x) = cv::Vec3b(
                static_cast<uint8_t>(x),
                static_cast<uint8_t>(x + 1),
                static_cast<uint8_t>(x + 2));
        }
        reverse_image::invert<true, true>(work, work);
        reverse_image::invert<true, true>(work, work);
        bool ok = true;
        for (int x = 0; x < 64; ++x) {
            if (work.at<cv::Vec3b>(0, x)[0] != x) { ok = false; break; }
        }
        std::printf(ok ? "PASS 180-64 in-place\n" : "FAIL 180-64 in-place\n");
    }

    // Test 4: 1600x1200 LR out-place (real size)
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
        reverse_image::invert<false, true>(src, mid);
        reverse_image::invert<false, true>(mid, dst);
        bool ok = true;
        for (int y = 0; y < 1200 && ok; ++y) {
            for (int x = 0; x < 1600; ++x) {
                if (dst.at<cv::Vec3b>(y, x) != src.at<cv::Vec3b>(y, x)) {
                    std::printf("FAIL LR1600 out-place @ y=%d x=%d\n", y, x);
                    ok = false; break;
                }
            }
        }
        if (ok) std::printf("PASS LR1600 out-place\n");
    }

    return 0;
}
