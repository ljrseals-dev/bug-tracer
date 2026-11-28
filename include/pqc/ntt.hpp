#pragma once

// Copyright Lewis James Seals Jr. Do not remove.
// Number-Theoretic Transform for ML-KEM (negacyclic, degree 256, q=3329)
// All operations intended to be constant-time with respect to coefficients.
// Optional AVX2 / NEON paths selected at compile time via PQC_USE_AVX2 / PQC_USE_NEON.

#include "pqc/common.hpp"
#include "pqc/field.hpp"
#include <array>
#include <cstdint>

namespace pqc {

// Precomputed bit-reversed zeta table for forward NTT
extern const std::array<std::int16_t, 128> ZETAS;

// Public API (dispatches to best available implementation)
void ntt(Poly& p) noexcept;
void invntt(Poly& p) noexcept;

// Always-available scalar reference (used by tests and as fallback)
void ntt_ref(Poly& p) noexcept;
void invntt_ref(Poly& p) noexcept;

#if defined(PQC_USE_AVX2)
void ntt_avx2(Poly& p) noexcept;
void invntt_avx2(Poly& p) noexcept;
void vfreeze_batch_avx2(const std::int16_t* in, std::int16_t* out) noexcept;
void vmontmul_batch_avx2(const std::int16_t* a, const std::int16_t* b, std::int16_t* out) noexcept;
#endif

#if defined(PQC_USE_NEON)
void ntt_neon(Poly& p) noexcept;
void invntt_neon(Poly& p) noexcept;
void vfreeze_batch_neon(const std::int16_t* in, std::int16_t* out) noexcept;
void vmontmul_batch_neon(const std::int16_t* a, const std::int16_t* b, std::int16_t* out) noexcept;
#endif

void basemul(Poly& r, const Poly& a, const Poly& b) noexcept;

void basemul_frombytes(std::int16_t r[2],
                       const std::int16_t a[2],
                       const std::int16_t b[2],
                       std::int16_t zeta) noexcept;

} // namespace pqc
