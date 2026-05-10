#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(__SSSE3__) || defined(__AVX2__) || defined(__AVX__)
    #include <immintrin.h>
    #define REVERSE_IMAGE_HAS_SSSE3 1
#else
    #define REVERSE_IMAGE_HAS_SSSE3 0
#endif

namespace reverse_image::detail {

#if REVERSE_IMAGE_HAS_SSSE3

// Reverse the BGR-pixel order within a 48-byte block (16 pixels) held in three
// XMM registers. Each output XMM is composed by OR-ing 1..3 PSHUFB results
// (PSHUFB zeroes a destination byte when the source-mask byte has its high bit
// set, so we sum non-overlapping contributions from a, b, c).
static inline void reverse_48b(__m128i a, __m128i b, __m128i c,
                               __m128i& ao, __m128i& bo, __m128i& co) noexcept {
    // ao[0..14] from c, ao[15] from b[14] (input byte 30 = pixel 10's B)
    const __m128i mask_a   = _mm_setr_epi8(13,14,15,10,11,12,7,8,9,4,5,6,1,2,3,-128);
    const __m128i mask_afb = _mm_setr_epi8(-128,-128,-128,-128,-128,-128,-128,-128,
                                           -128,-128,-128,-128,-128,-128,-128,14);
    const __m128i mask_bfa = _mm_setr_epi8(-128,-128,-128,-128,-128,-128,-128,-128,
                                           -128,-128,-128,-128,-128,-128,15,-128);
    const __m128i mask_bfb = _mm_setr_epi8(15,-128,11,12,13,8,9,10,5,6,7,2,3,4,-128,0);
    const __m128i mask_bfc = _mm_setr_epi8(-128,0,-128,-128,-128,-128,-128,-128,
                                           -128,-128,-128,-128,-128,-128,-128,-128);
    const __m128i mask_cfa = _mm_setr_epi8(-128,12,13,14,9,10,11,6,7,8,3,4,5,0,1,2);
    const __m128i mask_cfb = _mm_setr_epi8(1,-128,-128,-128,-128,-128,-128,-128,
                                           -128,-128,-128,-128,-128,-128,-128,-128);

    ao = _mm_or_si128(_mm_shuffle_epi8(c, mask_a),
                      _mm_shuffle_epi8(b, mask_afb));
    bo = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(a, mask_bfa),
                         _mm_shuffle_epi8(b, mask_bfb)),
            _mm_shuffle_epi8(c, mask_bfc));
    co = _mm_or_si128(_mm_shuffle_epi8(a, mask_cfa),
                      _mm_shuffle_epi8(b, mask_cfb));
}

#endif // REVERSE_IMAGE_HAS_SSSE3

static inline void reverse_pixels_scalar_inplace(uint8_t* p, std::size_t n) noexcept {
    if (n < 2) return;
    std::size_t l = 0, r = n - 1;
    while (l < r) {
        uint8_t* pL = p + l * 3;
        uint8_t* pR = p + r * 3;
        std::swap(pL[0], pR[0]);
        std::swap(pL[1], pR[1]);
        std::swap(pL[2], pR[2]);
        ++l; --r;
    }
}

static inline void reverse_pixels_scalar_outplace(const uint8_t* src, uint8_t* dst,
                                                   std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        const uint8_t* s = src + i * 3;
        uint8_t* d = dst + (n - 1 - i) * 3;
        d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
    }
}

// In-place pixel reversal of n BGR pixels starting at p.
// Two-pointer SSSE3 block exchange; scalar tail covers the middle 0..31 pixels.
inline void reverse_pixels_inplace(uint8_t* p, std::size_t n) noexcept {
#if REVERSE_IMAGE_HAS_SSSE3
    if (n < 32) {
        reverse_pixels_scalar_inplace(p, n);
        return;
    }
    uint8_t* L = p;
    uint8_t* R = p + (n - 16) * 3;

    while (L + 48 <= R) {
        __m128i la = _mm_loadu_si128(reinterpret_cast<const __m128i*>(L + 0));
        __m128i lb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(L + 16));
        __m128i lc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(L + 32));
        __m128i ra = _mm_loadu_si128(reinterpret_cast<const __m128i*>(R + 0));
        __m128i rb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(R + 16));
        __m128i rc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(R + 32));

        __m128i lao, lbo, lco, rao, rbo, rco;
        reverse_48b(la, lb, lc, lao, lbo, lco);
        reverse_48b(ra, rb, rc, rao, rbo, rco);

        _mm_storeu_si128(reinterpret_cast<__m128i*>(L + 0),  rao);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(L + 16), rbo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(L + 32), rco);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(R + 0),  lao);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(R + 16), lbo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(R + 32), lco);

        L += 48;
        R -= 48;
    }

    std::size_t l = static_cast<std::size_t>(L - p) / 3;
    std::size_t r = n - 1 - l;
    while (l < r) {
        uint8_t* pL = p + l * 3;
        uint8_t* pR = p + r * 3;
        std::swap(pL[0], pR[0]);
        std::swap(pL[1], pR[1]);
        std::swap(pL[2], pR[2]);
        ++l; --r;
    }
#else
    reverse_pixels_scalar_inplace(p, n);
#endif
}

// Out-of-place pixel reversal: write reversed copy of n pixels from src to dst.
// src and dst must not overlap.
inline void reverse_pixels_outplace(const uint8_t* src, uint8_t* dst,
                                    std::size_t n) noexcept {
#if REVERSE_IMAGE_HAS_SSSE3
    if (n < 16) {
        reverse_pixels_scalar_outplace(src, dst, n);
        return;
    }
    const uint8_t* s = src;
    uint8_t* d = dst + (n - 16) * 3;

    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 0));
        __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
        __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
        __m128i ao, bo, co;
        reverse_48b(a, b, c, ao, bo, co);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 0),  ao);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), bo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), co);
        s += 48;
        d -= 48;
    }
    // Tail: i..n-1 in src maps to (n-1-i)..0 in dst
    for (; i < n; ++i) {
        const uint8_t* sp = src + i * 3;
        uint8_t* dp = dst + (n - 1 - i) * 3;
        dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
    }
#else
    reverse_pixels_scalar_outplace(src, dst, n);
#endif
}

} // namespace reverse_image::detail
