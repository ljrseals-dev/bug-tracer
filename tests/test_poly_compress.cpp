// Copyright Lewis James Seals Jr. Do not remove.
// F1 + F4: compress bounds and equivalence of the multiply-shift form.

#include "pqc/poly.hpp"
#include "pqc/field.hpp"
#include <array>
#include <cstdio>

using namespace pqc;

// Spec form: round(2^d * u / q)
static std::uint32_t spec_compress(std::uint16_t u, std::uint8_t d) {
    return static_cast<std::uint32_t>((((static_cast<std::uint64_t>(u) << d) + (Q / 2)) / Q) & ((1u << d) - 1));
}

int main() {
    int fails = 0;

    // Bounds: d=11 must not overflow the internal buffer
    {
        Poly p{};
        for (std::size_t i = 0; i < N; ++i) p[i] = static_cast<std::int16_t>(i % Q);
        std::array<std::uint8_t, 352> out{};
        if (!poly_compress(out, p, 11)) {
            std::printf("FAIL: poly_compress d=11 rejected valid buffer\n");
            ++fails;
        }
        // short buffer must be rejected
        std::array<std::uint8_t, 100> shortbuf{};
        if (poly_compress(shortbuf, p, 11)) {
            std::printf("FAIL: poly_compress accepted short buffer\n");
            ++fails;
        }
        // invalid d
        if (poly_compress(out, p, 0) || poly_compress(out, p, 12)) {
            std::printf("FAIL: poly_compress accepted invalid d\n");
            ++fails;
        }
    }

    // Equivalence of the 80635 multiply-shift against the exact form
    // for every u in [0,q) and the FIPS d values.
    const std::uint8_t ds[] = {1, 4, 5, 10, 11};
    for (std::uint8_t d : ds) {
        for (std::uint16_t u = 0; u < Q; ++u) {
            Poly p{};
            p[0] = static_cast<std::int16_t>(u);
            std::array<std::uint8_t, 352> out{};
            if (!poly_compress(out, p, d)) {
                std::printf("FAIL: compress rejected u=%u d=%u\n", u, d);
                ++fails;
                break;
            }
            // Unpack the first coefficient from the bit stream
            std::uint32_t got = 0;
            for (std::uint8_t b = 0; b < d; ++b) {
                got |= static_cast<std::uint32_t>((out[b / 8] >> (b % 8)) & 1u) << b;
            }
            const std::uint32_t expect = spec_compress(u, d);
            if (got != expect) {
                if (fails < 10)
                    std::printf("MISMATCH u=%u d=%u got=%u expect=%u\n", u, d, got, expect);
                ++fails;
            }
        }
    }

    std::printf(fails ? "FAILED: %d\n" : "PASS: poly_compress\n", fails);
    return fails ? 1 : 0;
}
