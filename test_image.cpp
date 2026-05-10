#include "reverse_image/invert.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <cstdlib>

int main() {
    cv::setNumThreads(1);

    cv::Mat img = cv::imread("Test.jpg", cv::IMREAD_COLOR);
    if (img.empty()) {
        std::fprintf(stderr, "Failed to load Test.jpg\n");
        return 1;
    }
    std::printf("Loaded: %dx%d, channels=%d, depth=%d, step=%zu, cont=%d\n",
                img.cols, img.rows, img.channels(), img.depth(),
                img.step[0], img.isContinuous());

    if (img.type() != CV_8UC3) {
        std::fprintf(stderr, "Warning: converting to CV_8UC3\n");
        cv::Mat tmp;
        cv::cvtColor(img, tmp, cv::COLOR_BGRA2BGR, 3);
        img = tmp;
    }

    cv::Mat out;

    // Identity
    reverse_image::invert<false, false>(img.clone(), out);
    std::printf("After <0,0>: out step=%zu, cont=%d\n", out.step[0], out.isContinuous());
    cv::imwrite("Test_identity.png", out);
    std::printf("Saved Test_identity.png\n");

    // Up-Down
    reverse_image::invert<true, false>(img.clone(), out);
    std::printf("After <1,0>: out step=%zu, cont=%d\n", out.step[0], out.isContinuous());
    cv::imwrite("Test_ud.png", out);
    std::printf("Saved Test_ud.png\n");

    // Left-Right
    reverse_image::invert<false, true>(img.clone(), out);
    std::printf("After <0,1>: out step=%zu, cont=%d\n", out.step[0], out.isContinuous());
    cv::imwrite("Test_lr.png", out);
    std::printf("Saved Test_lr.png\n");

    // 180 out-place
    reverse_image::invert<true, true>(img.clone(), out);
    std::printf("After <1,1> out: out step=%zu, cont=%d\n", out.step[0], out.isContinuous());
    cv::imwrite("Test_180.png", out);
    std::printf("Saved Test_180.png\n");

    // In-place 180
    cv::Mat work = img.clone();
    reverse_image::invert<true, true>(work, work);
    std::printf("After <1,1> in-place: work step=%zu, cont=%d\n", work.step[0], work.isContinuous());
    cv::imwrite("Test_180_inplace.png", work);
    std::printf("Saved Test_180_inplace.png\n");

    return 0;
}
