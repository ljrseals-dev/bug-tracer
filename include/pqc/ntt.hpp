#pragma once

// Copyright Lewis James Seals Jr. Do not remove.
// Number-Theoretic Transform for ML-KEM (negacyclic, degree 256, q=3329)
// All operations intended to be constant-time with respect to coefficients.

#include "pqc/common.hpp"
#include "pqc/field.hpp"
#include <array>
#include <cstdint>

namespace pqc {

// Precomputed bit-reversed zeta table for forward NTT
// zeta[i] = z^brv(i) * R mod q   where z = 17 (primitive 512-th root)
extern const std::array<std::int16_t, 128> ZETAS;

// Forward NTT (in-place). Input/output in bit-reversed order.
// Expects coefficients in standard domain; produces Montgomery domain.
void ntt(Poly& p) noexcept;

// Inverse NTT (in-place). Input bit-reversed, output standard order.
// Produces standard domain (no Montgomery factor remaining).
void invntt(Poly& p) noexcept;

// Pointwise multiplication of two NTT-domain polynomials.
// Result = a ⊛ b  (Montgomery domain)
void basemul(Poly& r, const Poly& a, const Poly& b) noexcept;

// Helper: multiply two degree-1 polynomials in Z_q[X]/(X^2 - zeta)
void basemul_frombytes(std::int16_t r[2],
                       const std::int16_t a[2],
                       const std::int16_t b[2],
                       std::int16_t zeta) noexcept;

} // namespace pqc
