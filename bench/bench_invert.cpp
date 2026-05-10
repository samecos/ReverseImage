#include "reverse_image/invert.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using clk = std::chrono::steady_clock;

struct Stats {
    double min_us;
    double mean_us;
    double median_us;
    double p95_us;
    double p99_us;
    double max_us;
};

static Stats summarize(std::vector<double>& us) {
    std::sort(us.begin(), us.end());
    const std::size_t n = us.size();
    double sum = 0.0;
    for (double x : us) sum += x;
    auto pct = [&](double p) {
        std::size_t idx = static_cast<std::size_t>((n - 1) * p);
        return us[idx];
    };
    return { us.front(), sum / static_cast<double>(n),
             pct(0.50), pct(0.95), pct(0.99), us.back() };
}

static volatile std::uint64_t g_anti_elide = 0;

static void correctness_smoke() {
    cv::Mat src(4, 4, CV_8UC3);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            cv::Vec3b& p = src.at<cv::Vec3b>(y, x);
            p[0] = static_cast<uint8_t>(y * 4 + x);
            p[1] = 0;
            p[2] = 0;
        }
    }

    auto check = [](bool ok, const char* msg) {
        if (!ok) {
            std::fprintf(stderr, "Correctness smoke FAILED: %s\n", msg);
            std::abort();
        }
    };

    {
        cv::Mat dst;
        reverse_image::invert<false, false>(src, dst);
        check(dst.at<cv::Vec3b>(0, 0)[0] == 0,  "<0,0> dst(0,0)");
        check(dst.at<cv::Vec3b>(3, 3)[0] == 15, "<0,0> dst(3,3)");
    }
    {
        cv::Mat dst;
        reverse_image::invert<true, false>(src, dst);
        check(dst.at<cv::Vec3b>(0, 0)[0] == 12, "<1,0> dst(0,0)");
        check(dst.at<cv::Vec3b>(3, 3)[0] == 3,  "<1,0> dst(3,3)");
    }
    {
        cv::Mat dst;
        reverse_image::invert<false, true>(src, dst);
        check(dst.at<cv::Vec3b>(0, 0)[0] == 3,  "<0,1> dst(0,0)");
        check(dst.at<cv::Vec3b>(3, 3)[0] == 12, "<0,1> dst(3,3)");
    }
    {
        cv::Mat dst;
        reverse_image::invert<true, true>(src, dst);
        check(dst.at<cv::Vec3b>(0, 0)[0] == 15, "<1,1> dst(0,0)");
        check(dst.at<cv::Vec3b>(3, 3)[0] == 0,  "<1,1> dst(3,3)");
    }
    {
        cv::Mat work = src.clone();
        reverse_image::invert<true, true>(work, work);
        check(work.at<cv::Vec3b>(0, 0)[0] == 15, "in-place <1,1> work(0,0)");
        check(work.at<cv::Vec3b>(3, 3)[0] == 0,  "in-place <1,1> work(3,3)");
    }

    std::printf("Correctness smoke: OK\n");
}

template <bool UD, bool LR>
static Stats measure_cell(int h, int w, bool in_place) {
    constexpr int WARMUP = 200;
    constexpr int N = 1000;

    cv::Mat work(h, w, CV_8UC3);
    cv::randu(work, cv::Scalar::all(0), cv::Scalar::all(256));
    cv::Mat dst;
    dst.create(h, w, CV_8UC3);

    if (in_place) {
        for (int i = 0; i < WARMUP; ++i) reverse_image::invert<UD, LR>(work, work);
    } else {
        for (int i = 0; i < WARMUP; ++i) reverse_image::invert<UD, LR>(work, dst);
    }

    std::vector<double> us;
    us.reserve(N);

    if (in_place) {
        for (int i = 0; i < N; ++i) {
            auto t0 = clk::now();
            reverse_image::invert<UD, LR>(work, work);
            auto t1 = clk::now();
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        g_anti_elide += work.ptr<uint8_t>(0)[0];
    } else {
        for (int i = 0; i < N; ++i) {
            auto t0 = clk::now();
            reverse_image::invert<UD, LR>(work, dst);
            auto t1 = clk::now();
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        g_anti_elide += dst.ptr<uint8_t>(0)[0];
    }

    return summarize(us);
}

static const char* verdict_for(double p99_us, double budget_us, int h, bool is_hard) {
    if (is_hard) {
        return (p99_us <= budget_us) ? "PASS *" : "FAIL *";
    }
    if (h == 2000) {
        return (p99_us <= budget_us) ? "PASS"   : "INFO";
    }
    return (p99_us <= budget_us) ? "PASS"   : "WARN";
}

static void print_row(int h, int w, const char* cfg, const char* place,
                      const Stats& s, double budget_us, bool is_hard) {
    std::printf("  %4dx%-4d  %s   %3s  %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f  %s\n",
                w, h, cfg, place,
                s.min_us, s.mean_us, s.median_us, s.p95_us, s.p99_us, s.max_us,
                verdict_for(s.p99_us, budget_us, h, is_hard));
}

int main() {
    cv::setNumThreads(1);
    cv::setUseOptimized(true);

    correctness_smoke();

    std::printf("\nReverseImage benchmark - single-threaded (cv::setNumThreads(1))\n");
    std::printf("OpenCV %d.%d.%d  warmup=200  measured=1000  budget P99 <= 500.000 us  (hard: 1600x1200, <1,1>)\n\n",
                CV_MAJOR_VERSION, CV_MINOR_VERSION, CV_SUBMINOR_VERSION);
    std::printf("  size       cfg     place        min      mean    median       p95       p99       max  verdict\n");
    std::printf("  ---------------------------------------------------------------------------------------------------\n");

    constexpr double BUDGET = 500.0;
    bool hard_pass = false;

    auto run_size = [&](int h, int w) {
        const bool is_hard = (h == 1200 && w == 1600);

        Stats s;
        s = measure_cell<false, false>(h, w, false);
        print_row(h, w, "<0,0>", "out", s, BUDGET, false);
        s = measure_cell<false, false>(h, w, true);
        print_row(h, w, "<0,0>", "in ", s, BUDGET, false);

        s = measure_cell<true,  false>(h, w, false);
        print_row(h, w, "<1,0>", "out", s, BUDGET, false);
        s = measure_cell<true,  false>(h, w, true);
        print_row(h, w, "<1,0>", "in ", s, BUDGET, false);

        s = measure_cell<false, true >(h, w, false);
        print_row(h, w, "<0,1>", "out", s, BUDGET, false);
        s = measure_cell<false, true >(h, w, true);
        print_row(h, w, "<0,1>", "in ", s, BUDGET, false);

        s = measure_cell<true,  true >(h, w, false);
        print_row(h, w, "<1,1>", "out", s, BUDGET, is_hard);
        if (is_hard && s.p99_us <= BUDGET) hard_pass = true;
        s = measure_cell<true,  true >(h, w, true);
        print_row(h, w, "<1,1>", "in ", s, BUDGET, is_hard);
        if (is_hard && s.p99_us <= BUDGET) hard_pass = true;
    };

    run_size(720,  1280);
    run_size(1200, 1600);
    run_size(2000, 2000);

    std::printf("  ---------------------------------------------------------------------------------------------------\n");
    std::printf("  * = hard PASS criterion (1600x1200, <1,1>)\n");
    std::printf("  INFO on 2000x2000 means above 500 us budget (memory-bandwidth bound, expected)\n");
    std::printf("\n[anti-elide sink: %llu]\n", static_cast<unsigned long long>(g_anti_elide));
    std::printf("\nFinal: %s\n", hard_pass ? "PASS" : "FAIL");

    return hard_pass ? 0 : 1;
}
