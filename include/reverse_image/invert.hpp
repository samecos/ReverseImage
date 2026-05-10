#pragma once
#include "reverse_image/hflip_simd.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>

namespace reverse_image {

// Compile-time-dispatched image flip for CV_8UC3.
//
//   <false, false>  identity (shallow assign when src and dst differ)
//   <true,  false>  vertical flip   (delegates to cv::flip code 0 — already SIMD)
//   <false, true >  horizontal flip (custom SSSE3 per-row pixel reversal)
//   <true,  true >  180° rotation   (custom SSSE3 single-pass linear reversal)
//
// Why custom SSSE3 for the horizontal paths: cv::flip on CV_8UC3 with flipCode 1
// or -1 doesn't take a SIMD path in OpenCV 4.13 — measured ~1.5 ms at 1600x1200,
// ~7x slower than the vertical path. The detail::reverse_pixels_* helpers do a
// 16-pixel block reverse via _mm_shuffle_epi8 + OR-combine and saturate memory
// bandwidth instead.
template <bool UpDownFlip, bool LeftRightFlip>
inline void invert(const cv::Mat& src, cv::Mat& dst) noexcept {
    if constexpr (!UpDownFlip && !LeftRightFlip) {
        if (src.data != dst.data) {
            dst = src;
        }
        return;
    } else if constexpr (UpDownFlip && !LeftRightFlip) {
        cv::flip(src, dst, 0);
        return;
    } else {
        const int H = src.rows;
        const int W = src.cols;
        const std::size_t pixels_per_row = static_cast<std::size_t>(W);
        const bool inplace = (src.data == dst.data);

        if (!inplace) {
            dst.create(src.size(), src.type());
        }

        if constexpr (!UpDownFlip && LeftRightFlip) {
            if (inplace) {
                for (int y = 0; y < H; ++y) {
                    detail::reverse_pixels_inplace(dst.ptr<uint8_t>(y),
                                                   pixels_per_row);
                }
            } else {
                for (int y = 0; y < H; ++y) {
                    detail::reverse_pixels_outplace(src.ptr<uint8_t>(y),
                                                    dst.ptr<uint8_t>(y),
                                                    pixels_per_row);
                }
            }
        } else { // UD && LR -> 180°
            if (inplace && src.isContinuous()) {
                detail::reverse_pixels_inplace(dst.ptr<uint8_t>(0),
                                               static_cast<std::size_t>(H) * W);
                return;
            }
            if (!inplace && src.isContinuous() && dst.isContinuous() &&
                src.step == dst.step) {
                detail::reverse_pixels_outplace(src.ptr<uint8_t>(0),
                                                dst.ptr<uint8_t>(0),
                                                static_cast<std::size_t>(H) * W);
                return;
            }
            // Padded / non-continuous fallback: per-row reverse + UD remap.
            if (inplace) {
                const int half = H / 2;
                for (int y = 0; y < half; ++y) {
                    uint8_t* top = dst.ptr<uint8_t>(y);
                    uint8_t* bot = dst.ptr<uint8_t>(H - 1 - y);
                    for (int x = 0; x < W; ++x) {
                        const int xb = (W - 1 - x) * 3;
                        const int xt = x * 3;
                        std::swap(top[xt + 0], bot[xb + 0]);
                        std::swap(top[xt + 1], bot[xb + 1]);
                        std::swap(top[xt + 2], bot[xb + 2]);
                    }
                }
                if (H & 1) {
                    detail::reverse_pixels_inplace(dst.ptr<uint8_t>(half),
                                                   pixels_per_row);
                }
            } else {
                for (int y = 0; y < H; ++y) {
                    detail::reverse_pixels_outplace(src.ptr<uint8_t>(y),
                                                    dst.ptr<uint8_t>(H - 1 - y),
                                                    pixels_per_row);
                }
            }
        }
    }
}

} // namespace reverse_image
