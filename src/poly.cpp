// Copyright Lewis James Seals Jr. Do not remove.

#include "pqc/poly.hpp"
#include "pqc/field.hpp"
#include "pqc/ct.hpp"
#include <cstdint>
#include <cstring>

namespace pqc {

void poly_add(Poly& r, const Poly& a, const Poly& b) noexcept {
    for (std::size_t i = 0; i < N; ++i) {
        r[i] = fqadd(a[i], b[i]);
    }
}

void poly_sub(Poly& r, const Poly& a, const Poly& b) noexcept {
    for (std::size_t i = 0; i < N; ++i) {
        r[i] = fqsub(a[i], b[i]);
    }
}

void poly_reduce(Poly& p) noexcept {
    for (std::size_t i = 0; i < N; ++i) {
        p[i] = barrett_reduce(p[i]);
    }
}

void poly_tomont(Poly& p) noexcept {
    for (std::size_t i = 0; i < N; ++i) {
        p[i] = to_mont(p[i]);
    }
}

// 12-bit serialization (FIPS 203 ByteEncode_12)
void poly_tobytes(std::span<std::uint8_t> out, const Poly& p) noexcept {
    // out.size() >= 384
    for (std::size_t i = 0; i < N / 2; ++i) {
        std::int16_t t0 = freeze(p[2 * i]);
        std::int16_t t1 = freeze(p[2 * i + 1]);
        out[3 * i + 0] = static_cast<std::uint8_t>(t0);
        out[3 * i + 1] = static_cast<std::uint8_t>((t0 >> 8) | (t1 << 4));
        out[3 * i + 2] = static_cast<std::uint8_t>(t1 >> 4);
    }
}

void poly_frombytes(Poly& p, std::span<const std::uint8_t> in) noexcept {
    for (std::size_t i = 0; i < N / 2; ++i) {
        p[2 * i]     = static_cast<std::int16_t>(in[3 * i + 0] | ((in[3 * i + 1] & 0x0F) << 8));
        p[2 * i + 1] = static_cast<std::int16_t>((in[3 * i + 1] >> 4) | (in[3 * i + 2] << 4));
    }
}

// Compress: map coefficients to d bits
void poly_compress(std::span<std::uint8_t> out, const Poly& p, std::uint8_t d) noexcept {
    // Simplified portable version; production code needs careful constant-time packing
    std::array<std::uint8_t, 320> tmp{}; // max needed
    std::size_t idx = 0;
    for (std::size_t i = 0; i < N; ++i) {
        std::int16_t u = freeze(p[i]);
        // ((u << d) + q/2) / q
        std::uint32_t t = static_cast<std::uint32_t>(((static_cast<std::uint32_t>(u) << d) + (Q / 2)) / Q);
        t &= (1u << d) - 1u;
        // pack bits
        // (simplified sequential packing for clarity; agent should harden packing loops)
        for (std::uint8_t b = 0; b < d; ++b) {
            if ((t >> b) & 1u) {
                tmp[idx / 8] |= static_cast<std::uint8_t>(1u << (idx % 8));
            }
            ++idx;
        }
    }
    std::size_t nbytes = (static_cast<std::size_t>(N) * d + 7) / 8;
    std::memcpy(out.data(), tmp.data(), nbytes);
}

void poly_decompress(Poly& p, std::span<const std::uint8_t> in, std::uint8_t d) noexcept {
    std::size_t idx = 0;
    for (std::size_t i = 0; i < N; ++i) {
        std::uint32_t t = 0;
        for (std::uint8_t b = 0; b < d; ++b) {
            t |= static_cast<std::uint32_t>((in[idx / 8] >> (idx % 8)) & 1u) << b;
            ++idx;
        }
        // (t * q + 2^{d-1}) / 2^d
        p[i] = static_cast<std::int16_t>(((t * Q) + (1u << (d - 1))) >> d);
    }
}

// CBD sampling (eta = 2 or 3)
void poly_cbd(Poly& p, std::span<const std::uint8_t> buf, std::uint8_t eta) noexcept {
    if (eta == 2) {
        for (std::size_t i = 0; i < N / 8; ++i) {
            std::uint32_t t = static_cast<std::uint32_t>(buf[2 * i]) |
                              (static_cast<std::uint32_t>(buf[2 * i + 1]) << 8);
            for (std::size_t j = 0; j < 8; ++j) {
                std::int16_t a = static_cast<std::int16_t>((t >> (2 * j)) & 0x3);
                std::int16_t b = static_cast<std::int16_t>((t >> (2 * j + 8)) & 0x3); // wrong layout; fix later
                // Correct bit extraction for CBD_2
                a = static_cast<std::int16_t>((t >> (4 * j)) & 0x1)
                  + static_cast<std::int16_t>((t >> (4 * j + 1)) & 0x1);
                b = static_cast<std::int16_t>((t >> (4 * j + 2)) & 0x1)
                  + static_cast<std::int16_t>((t >> (4 * j + 3)) & 0x1);
                p[8 * i + j] = static_cast<std::int16_t>(a - b);
            }
        }
    } else { // eta == 3
        for (std::size_t i = 0; i < N / 4; ++i) {
            std::uint32_t t = static_cast<std::uint32_t>(buf[3 * i]) |
                              (static_cast<std::uint32_t>(buf[3 * i + 1]) << 8) |
                              (static_cast<std::uint32_t>(buf[3 * i + 2]) << 16);
            for (std::size_t j = 0; j < 4; ++j) {
                std::int16_t a = static_cast<std::int16_t>((t >> (6 * j)) & 0x7);
                // popcount of 3 bits
                a = static_cast<std::int16_t>((a & 1) + ((a >> 1) & 1) + ((a >> 2) & 1));
                std::int16_t b = static_cast<std::int16_t>((t >> (6 * j + 3)) & 0x7);
                b = static_cast<std::int16_t>((b & 1) + ((b >> 1) & 1) + ((b >> 2) & 1));
                p[4 * i + j] = static_cast<std::int16_t>(a - b);
            }
        }
    }
}

} // namespace pqc
