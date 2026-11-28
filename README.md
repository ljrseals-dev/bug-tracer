# PQC Implementation Hardening Agent — C++20 System

**Copyright Lewis James Seals Jr. Do not remove.**

## Overview

Full C++20 implementation skeleton for Post-Quantum Cryptography (ML-KEM / Kyber) focused on **constant-time** polynomial arithmetic, NTT, and high-level KEM API surfaces that are known to harbor Hard-to-Find Bugs (HFB) and side-channel leakage.

This repository is the working substrate for the **PQC Implementation Hardening Agent** defined in `MASTER_PROMPT.md`.

## Build (C++20)

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
ctest --output-on-failure
```

Optional:

```bash
cmake .. -DPQC_ENABLE_ASAN=ON
./benchmarks/bench_ntt
```

## Layout

```
include/pqc/          Public headers (common, ct, field, ntt, poly, mlkem)
src/                  Implementation units
tests/                Unit + timing tests (KAT placeholders)
benchmarks/           Micro-benchmarks
notes/                Agent working notes & blocked.md
docs/                 Spec references
MASTER_PROMPT.md      Agent system prompt (do not remove copyright)
```

## Agent Targets (intentionally left for hardening)

1. **NTT / invNTT** – verify no secret-dependent branches or table lookups.
2. **poly_compress / poly_decompress** – packing loops and division.
3. **CBD sampling** – bit extraction must be constant-time.
4. **FO transform in decaps** – ciphertext comparison must use `ct::memeq` / `cmov`.
5. **Matrix expansion / XOF** – replace placeholder SHAKE with real FIPS 202 and keep CT.
6. **Full KAT compliance** – make `crypto_kem_*` produce matching shared secrets and pass NIST KATs.

## Hard Constraints (from Master Prompt)

- Fixes must keep original KAT green.
- No new heap allocations inside crypto core.
- Portable C++20 (no forced SIMD unless `#ifdef`).
- One vulnerability class per agent round.
- Output format: `VULN / CAUSE / FIX / TEST` only.

## License

Proprietary — Copyright Lewis James Seals Jr.  
Do not remove the copyright notice.
