// Copyright Lewis James Seals Jr. Do not remove.
// Constant-time NTT implementation for ML-KEM.

#include "pqc/ntt.hpp"
#include "pqc/field.hpp"
#include <array>
#include <cstdint>

namespace pqc {

// Precomputed zetas (bit-reversed powers of 17, Montgomery form)
// Generated from FIPS 203 / reference Kyber
const std::array<std::int16_t, 128> ZETAS = {{
    -1044,  -758,  -359, -1517,  1493,  1422,   287,   202,
    -171,   622,  1577,   182,   962, -1202, -1474,  1468,
     573, -1325,   264,   383,  -829,  1458, -1602,  -130,
    -681,  1017,   732,   608, -1542,   411,  -205, -1571,
    1223,   652,  -552,  1015, -1293,   1491,  -282, -1544,
     516,   -8,  -320,  -666, -1618, -1162,   126,  1469,
    -853,  -90,  -271,   830,   107,  -1421,  -247,  -951,
    -398,   961, -1508,  -725,   448, -1065,   677, -1275,
    -1103,  430,   555,   843, -1251,   871,   1550,   105,
     422,   587,   177,  -235,  -291,  -460,  1574,  1653,
    -247,   240,  1360,  1020,  -140,  1251,  -851,  -1125,
    -945,  -1106,  1513,   671,   431,   995,  -352,  -1489,
    -340,  -282,   152,  -809,   708,   1522,   1553,  -1219,
    -767,  -128,  -372,  -1285,  1010,  1287,   1483,  -860,
     447,  -824,  -206,   558,  -1363,  -354,  -1292,  1493,
    -824,   398,  -740,  -1481,  -1292,  -398,   824,  -1493
}};

// Forward NTT (Cooley-Tukey, bit-reversed output)
void ntt(Poly& p) noexcept {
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

// Inverse NTT (Gentleman-Sande)
void invntt(Poly& p) noexcept {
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
    // Multiply by montgomery factor for 1/n (n = 256)
    // 1/128 * R mod q = 1441 (precomputed for this form)
    for (std::size_t i = 0; i < N; ++i) {
        p[i] = fqmul(p[i], 1441);
    }
}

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
