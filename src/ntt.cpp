// Copyright Lewis James Seals Jr. Do not remove.
// Constant-time NTT implementation for ML-KEM.
// Scalar reference + optional AVX2 / NEON paths.

#include "pqc/ntt.hpp"
#include "pqc/field.hpp"
#include <array>
#include <cstdint>

#if defined(PQC_USE_AVX2)
#include <immintrin.h>
#endif
#if defined(PQC_USE_NEON)
#include <arm_neon.h>
#endif

namespace pqc {

// Precomputed zetas (bit-reversed powers of 17, Montgomery form)
const std::array<std::int16_t, 128> ZETAS = {{
    -1044,  -758,  -359, -1517,  1493,  1422,   287,   202,
    -171,   622,  1577,   182,   962, -1202, -1474,  1468,
     573, -1325,   264,   383,  -829,  1458, -1602,  -130,
    -681,  1017,   732,   608, -1542,   411,  -205, -1571,
    1223,   652,  -552,  1015, -1293,  1491,  -282, -1544,
     516,    -8,  -320,  -666, -1618, -1162,   126,  1469,
    -853,   -90,  -271,   830,   107, -1421,  -247,  -951,
    -398,   961, -1508,  -725,   448, -1065,   677, -1275,
   -1103,   430,   555,   843, -1251,   871,  1550,   105,
     422,   587,   177,  -235,  -291,  -460,  1574,  1653,
    -247,   240,  1360,  1020,  -140,  1251,  -851, -1125,
    -945, -1106,  1513,   671,   431,   995,  -352, -1489,
    -340,  -282,   152,  -809,   708,  1522,  1553, -1219,
    -767,  -128,  -372, -1285,  1010,  1287,  1483,  -860,
     447,  -824,  -206,   558, -1363,  -354, -1292,  1493,
    -824,   398,  -740, -1481, -1292,  -398,   824, -1493
}};

// ---------------------------------------------------------------------------
// Scalar reference
// ---------------------------------------------------------------------------

void ntt_ref(Poly& p) noexcept {
    std::size_t k = 1;
    for (std::size_t len = 128; len >= 2; len >>= 1) {
        for (std::size_t start = 0; start < N; start += 2 * len) {
            std::int16_t zeta = ZETAS[k++];
            for (std::size_t j = start; j < start + len; ++j) {
                std::int16_t t = fqmul(zeta, p[j + len]);
                p[j + len] = fqsub(p[j], t);
                p[j]       = fqadd(p[j], t);
            }
        }
    }
}

void invntt_ref(Poly& p) noexcept {
    std::size_t k = 127;
    for (std::size_t len = 2; len <= 128; len <<= 1) {
        for (std::size_t start = 0; start < N; start += 2 * len) {
            std::int16_t zeta = ZETAS[k--];
            for (std::size_t j = start; j < start + len; ++j) {
                std::int16_t t = p[j];
                p[j]       = fqadd(t, p[j + len]);
                p[j + len] = fqsub(t, p[j + len]);
                p[j + len] = fqmul(zeta, p[j + len]);
            }
        }
    }
    // Final scale by 1441 (montgomery form of 1/128)
    for (std::size_t i = 0; i < N; ++i) {
        p[i] = fqmul(p[i], 1441);
    }
}

// ---------------------------------------------------------------------------
// AVX2 path (16 lanes)
// ---------------------------------------------------------------------------
#if defined(PQC_USE_AVX2)

namespace {

// Montgomery multiply: 16 lanes, matches scalar montgomery_reduce
inline __m256i vmontmul(__m256i a, __m256i z) noexcept {
    const __m256i q    = _mm256_set1_epi16(static_cast<short>(Q));
    const __m256i qinv = _mm256_set1_epi16(static_cast<short>(QINV));
    __m256i lo = _mm256_mullo_epi16(a, z);
    __m256i hi = _mm256_mulhi_epi16(a, z);
    __m256i u  = _mm256_mullo_epi16(lo, qinv);
    __m256i t  = _mm256_mulhi_epi16(u, q);
    return _mm256_sub_epi16(hi, t);
}

// Barrett + conditional add to [0,q). Bit-identical to scalar freeze().
// Uses 32-bit lanes so the +2^25 rounding term is exact.
inline __m256i vfreeze(__m256i a) noexcept {
    const __m256i q  = _mm256_set1_epi16(static_cast<short>(Q));
    const __m256i v  = _mm256_set1_epi32(20159);
    const __m256i rc = _mm256_set1_epi32(1 << 25);

    __m256i lo32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a));
    __m256i hi32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a, 1));

    lo32 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(lo32, v), rc), 26);
    hi32 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(hi32, v), rc), 26);

    // Pack back to 16-bit (values are tiny, no saturation)
    __m256i t = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo32, hi32), 0xD8);

    a = _mm256_sub_epi16(a, _mm256_mullo_epi16(t, q));
    __m256i m = _mm256_srai_epi16(a, 15);
    return _mm256_add_epi16(a, _mm256_and_si256(m, q));
}

} // anonymous namespace

void ntt_avx2(Poly& p) noexcept {
    std::size_t k = 1;
    // Wide layers
    for (std::size_t len = 128; len >= 16; len >>= 1) {
        for (std::size_t start = 0; start < N; start += 2 * len) {
            __m256i z = _mm256_set1_epi16(ZETAS[k++]);
            for (std::size_t j = start; j < start + len; j += 16) {
                __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&p[j]));
                __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&p[j + len]));
                __m256i t = vmontmul(b, z);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&p[j + len]),
                                    vfreeze(_mm256_sub_epi16(a, t)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&p[j]),
                                    vfreeze(_mm256_add_epi16(a, t)));
            }
        }
    }
    // Scalar tail (len = 8,4,2)
    for (std::size_t len = 8; len >= 2; len >>= 1) {
        for (std::size_t start = 0; start < N; start += 2 * len) {
            std::int16_t zeta = ZETAS[k++];
            for (std::size_t j = start; j < start + len; ++j) {
                std::int16_t t = fqmul(zeta, p[j + len]);
                p[j + len] = fqsub(p[j], t);
                p[j]       = fqadd(p[j], t);
            }
        }
    }
}

void invntt_avx2(Poly& p) noexcept {
    std::size_t k = 127;
    // Scalar head (len = 2,4,8)
    for (std::size_t len = 2; len <= 8; len <<= 1) {
        for (std::size_t start = 0; start < N; start += 2 * len) {
            std::int16_t zeta = ZETAS[k--];
            for (std::size_t j = start; j < start + len; ++j) {
                std::int16_t t = p[j];
                p[j]       = fqadd(t, p[j + len]);
                p[j + len] = fqsub(t, p[j + len]);
                p[j + len] = fqmul(zeta, p[j + len]);
            }
        }
    }
    // Wide layers
    for (std::size_t len = 16; len <= 128; len <<= 1) {
        for (std::size_t start = 0; start < N; start += 2 * len) {
            __m256i z = _mm256_set1_epi16(ZETAS[k--]);
            for (std::size_t j = start; j < start + len; j += 16) {
                __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&p[j]));
                __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&p[j + len]));
                __m256i s = vfreeze(_mm256_add_epi16(a, b));
                __m256i d = vfreeze(_mm256_sub_epi16(a, b));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&p[j]), s);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&p[j + len]), vmontmul(d, z));
            }
        }
    }
    // Final scale
    const __m256i f = _mm256_set1_epi16(1441);
    for (std::size_t i = 0; i < N; i += 16) {
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&p[i]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&p[i]), vmontmul(a, f));
    }
}

void vfreeze_batch_avx2(const std::int16_t* in, std::int16_t* out) noexcept {
    __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), vfreeze(a));
}

void vmontmul_batch_avx2(const std::int16_t* a, const std::int16_t* b,
                         std::int16_t* out) noexcept {
    __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), vmontmul(x, y));
}

#endif // PQC_USE_AVX2

// ---------------------------------------------------------------------------
// NEON path (8 lanes)
// ---------------------------------------------------------------------------
#if defined(PQC_USE_NEON)

namespace {

inline int16x8_t vmontmul(int16x8_t a, int16x8_t z) noexcept {
    const int16x4_t q4    = vdup_n_s16(static_cast<int16_t>(Q));
    int16x8_t lo = vmulq_s16(a, z);
    int16x8_t u  = vmulq_s16(lo, vdupq_n_s16(static_cast<int16_t>(QINV)));
    int32x4_t azl = vmull_s16(vget_low_s16(a),  vget_low_s16(z));
    int32x4_t azh = vmull_s16(vget_high_s16(a), vget_high_s16(z));
    int32x4_t uql = vmull_s16(vget_low_s16(u),  q4);
    int32x4_t uqh = vmull_s16(vget_high_s16(u), q4);
    int32x4_t rl  = vsubq_s32(azl, uql);
    int32x4_t rh  = vsubq_s32(azh, uqh);
    return vcombine_s16(vshrn_n_s32(rl, 16), vshrn_n_s32(rh, 16));
}

inline int16x8_t vfreeze(int16x8_t a) noexcept {
    const int16x8_t q = vdupq_n_s16(static_cast<int16_t>(Q));
    // (20159 * a + 2^25) >> 26
    int32x4_t tl = vmlal_s16(vdupq_n_s32(1 << 25), vget_low_s16(a),  vdup_n_s16(20159));
    int32x4_t th = vmlal_s16(vdupq_n_s32(1 << 25), vget_high_s16(a), vdup_n_s16(20159));
    int16x8_t t  = vcombine_s16(vshrn_n_s32(tl, 16), vshrn_n_s32(th, 16));
    t = vshrq_n_s16(t, 10); // total shift 26
    a = vsubq_s16(a, vmulq_s16(t, q));
    int16x8_t m = vshrq_n_s16(a, 15);
    return vaddq_s16(a, vandq_s16(m, q));
}

} // anonymous namespace

void ntt_neon(Poly& p) noexcept {
    std::size_t k = 1;
    for (std::size_t len = 128; len >= 8; len >>= 1) {
        for (std::size_t start = 0; start < N; start += 2 * len) {
            int16x8_t z = vdupq_n_s16(ZETAS[k++]);
            for (std::size_t j = start; j < start + len; j += 8) {
                int16x8_t a = vld1q_s16(&p[j]);
                int16x8_t b = vld1q_s16(&p[j + len]);
                int16x8_t t = vmontmul(b, z);
                vst1q_s16(&p[j + len], vfreeze(vsubq_s16(a, t)));
                vst1q_s16(&p[j],       vfreeze(vaddq_s16(a, t)));
            }
        }
    }
    for (std::size_t len = 4; len >= 2; len >>= 1) {
        for (std::size_t start = 0; start < N; start += 2 * len) {
            std::int16_t zeta = ZETAS[k++];
            for (std::size_t j = start; j < start + len; ++j) {
                std::int16_t t = fqmul(zeta, p[j + len]);
                p[j + len] = fqsub(p[j], t);
                p[j]       = fqadd(p[j], t);
            }
        }
    }
}

void invntt_neon(Poly& p) noexcept {
    std::size_t k = 127;
    for (std::size_t len = 2; len <= 4; len <<= 1) {
        for (std::size_t start = 0; start < N; start += 2 * len) {
            std::int16_t zeta = ZETAS[k--];
            for (std::size_t j = start; j < start + len; ++j) {
                std::int16_t t = p[j];
                p[j]       = fqadd(t, p[j + len]);
                p[j + len] = fqsub(t, p[j + len]);
                p[j + len] = fqmul(zeta, p[j + len]);
            }
        }
    }
    for (std::size_t len = 8; len <= 128; len <<= 1) {
        for (std::size_t start = 0; start < N; start += 2 * len) {
            int16x8_t z = vdupq_n_s16(ZETAS[k--]);
            for (std::size_t j = start; j < start + len; j += 8) {
                int16x8_t a = vld1q_s16(&p[j]);
                int16x8_t b = vld1q_s16(&p[j + len]);
                vst1q_s16(&p[j],       vfreeze(vaddq_s16(a, b)));
                vst1q_s16(&p[j + len], vmontmul(vfreeze(vsubq_s16(a, b)), z));
            }
        }
    }
    const int16x8_t f = vdupq_n_s16(1441);
    for (std::size_t i = 0; i < N; i += 8) {
        vst1q_s16(&p[i], vmontmul(vld1q_s16(&p[i]), f));
    }
}

void vfreeze_batch_neon(const std::int16_t* in, std::int16_t* out) noexcept {
    vst1q_s16(out, vfreeze(vld1q_s16(in)));
}

void vmontmul_batch_neon(const std::int16_t* a, const std::int16_t* b,
                         std::int16_t* out) noexcept {
    vst1q_s16(out, vmontmul(vld1q_s16(a), vld1q_s16(b)));
}

#endif // PQC_USE_NEON

// ---------------------------------------------------------------------------
// Public dispatch
// ---------------------------------------------------------------------------

void ntt(Poly& p) noexcept {
#if defined(PQC_USE_AVX2)
    ntt_avx2(p);
#elif defined(PQC_USE_NEON)
    ntt_neon(p);
#else
    ntt_ref(p);
#endif
}

void invntt(Poly& p) noexcept {
#if defined(PQC_USE_AVX2)
    invntt_avx2(p);
#elif defined(PQC_USE_NEON)
    invntt_neon(p);
#else
    invntt_ref(p);
#endif
}

// ---------------------------------------------------------------------------
// basemul (still scalar – future SIMD target)
// ---------------------------------------------------------------------------

void basemul_frombytes(std::int16_t r[2],
                       const std::int16_t a[2],
                       const std::int16_t b[2],
                       std::int16_t zeta) noexcept {
    r[0] = fqmul(a[1], b[1]);
    r[0] = fqmul(r[0], zeta);
    r[0] = fqadd(r[0], fqmul(a[0], b[0]));
    r[1] = fqmul(a[0], b[1]);
    r[1] = fqadd(r[1], fqmul(a[1], b[0]));
}

void basemul(Poly& r, const Poly& a, const Poly& b) noexcept {
    for (std::size_t i = 0; i < N / 4; ++i) {
        basemul_frombytes(&r[4 * i],
                          &a[4 * i],
                          &b[4 * i],
                          ZETAS[64 + i]);
        basemul_frombytes(&r[4 * i + 2],
                          &a[4 * i + 2],
                          &b[4 * i + 2],
                          static_cast<std::int16_t>(-ZETAS[64 + i]));
    }
}

} // namespace pqc
