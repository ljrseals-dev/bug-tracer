# Exact `Compress_d` for ML-KEM by Fixed-Point Reciprocal Multiplication

## Why $80635 / 2^{28}$ Fails and $2580335 / 2^{33}$ Does Not

**Author:** Lewis James Seals Jr.  
**Project:** bug-tracer — PQC Implementation Hardening Agent  
**Finding:** F4  
**Copyright:** Copyright Lewis James Seals Jr. Do not remove.

---

## Abstract

ML-KEM polynomial compression must avoid secret-dependent division, so implementations replace division by $q = 3329$ with a multiply-and-shift operation. This note analyses the two multiplier constants used for that replacement in `bug-tracer`.

The original constant $80635$ with shift 28 produces incorrect outputs for $d = 5, 10, 11$: respectively 1, 8, and 16 mismatching coefficients. The replacement $2580335$ with shift 33 matches exact rounding for every coefficient at every width used by ML-KEM.

We give a one-line sufficient condition that explains both outcomes and flag how thin the margin is at $d = 11$.

## 1. Definition

For $u \in [0,q)$, the specification defines:

$$
\operatorname{Compress}_d(u)
=
\operatorname{round}\!\left(\frac{2^d u}{q}\right)
\bmod 2^d,
$$

with halves rounded up. ML-KEM uses:

$$
d \in \{1,4,5,10,11\}.
$$

Division is variable-time on some targets, so the hardened code computes the result as:

```cpp
c = (((u << d) * M) + (1 << (s - 1))) >> s;
c &= (1 << d) - 1;
```

Here, $M$ is a fixed-point approximation of $2^s/q$.

## 2. Sufficient condition for exactness

Let

$$
x = \frac{2^d u}{q} + \frac{1}{2}.
$$

The exact result before reduction modulo $2^d$ is $\lfloor x \rfloor$.

Because

$$
x = \frac{2\cdot 2^d u + q}{2q},
$$

it is a multiple of $1/(2q)$. Therefore, whenever $x$ is not an integer, it lies at least $1/(2q)$ below the next integer:

$$
\frac{1}{2q} \approx 1.502\times 10^{-4}.
$$

The approximation computes $x+\delta$, where

$$
\delta
=
2^d u\left(\frac{M}{2^s}-\frac{1}{q}\right).
$$

If

$$
\frac{M}{2^s}\geq\frac{1}{q}
\quad\text{and}\quad
\delta < \frac{1}{2q}
$$

for every allowed $u$, then the floor is unchanged.

Since $u<q$, the worst-case error is approximately

$$
\delta_{\max}
\approx
2^d\,q\left|\frac{M}{2^s}-\frac{1}{q}\right|,
$$

which is $2^d$ times the relative error of the constant.

## 3. The two constants

| Constant | Relative error $\times 10^{-6}$ | Bound at $d=11$ | Mismatches at $d=5/10/11$ | Verdict |
|---|---:|---:|---:|---|
| $80635/2^{28}$ | 5.74 | $1.2\times10^{-2}$ | 1 / 8 / 16 | Incorrect |
| $2580335/2^{33}$ | 0.0725 | $1.485\times10^{-4}$ | 0 / 0 / 0 | Exact (margin approximately 1%) |

### 3.1 The old constant: $80635/2^{28}$

$$
\frac{2^{28}}{q}=80635.46\ldots
$$

Thus $M=80635$ rounds down. Its relative error is approximately

$$
5.74\times10^{-6}.
$$

The bound $2^d\times5.74\times10^{-6}$ gives:

- $d=4$: $9.2\times10^{-5}$, below $1.502\times10^{-4}$, so the bound is safe.
- $d=5$: $1.84\times10^{-4}$, above the limit, so the sufficient condition fails.
- $d=11$: approximately $1.2\times10^{-2}$.

This matches the observed pattern: zero errors at $d=1$ and $d=4$, and failures at $d=5,10,11$.

A concrete case is $d=5, u=3277$. The exact value is

$$
\frac{32\cdot3277}{3329}+\frac{1}{2}
\approx 32.0003,
$$

so the correct output is $32\bmod32=0$. The under-estimating constant yields 31 instead.

### 3.2 The new constant: $2580335/2^{33}$

$$
\frac{2^{33}}{q}=2580334.81\ldots
$$

Thus $M=2580335$ rounds up by approximately 0.187. In exact integer terms,

$$
3329\cdot2580335-2^{33}=623.
$$

The relative error is approximately

$$
7.25\times10^{-8},
$$

and its positive sign satisfies the one-sided requirement.

At $d=11$, the bound is

$$
1.485\times10^{-4},
$$

against a limit of approximately

$$
1.502\times10^{-4}.
$$

### 3.3 Interpretation

The old multiplier underestimates the reciprocal. Its error can move a value across a rounding boundary, and the sufficient bound is exceeded at the larger compression widths.

The new multiplier overestimates the reciprocal by a much smaller amount. The error is positive and remains below the distance to the next integer for the widths considered. The $d=11$ case is close to the bound, so the exactness claim depends on retaining the stated constant, shift, rounding offset, input range, and width set.

## 4. Verification

Both constants were checked by exhaustive enumeration of all 3329 inputs at each width

$$
d\in\{1,4,5,10,11\},
$$

against exact integer rounding, using a short Python script.

The old constant reproduces the reported mismatches:

| Width | First reported failing input |
|---:|---:|
| $d=5$ | $u=3277$ |
| $d=10$ | $u=1237$ |
| $d=11$ | $u=1033$ |

The reported mismatch counts are 1, 8, and 16 for $d=5,10,11$, respectively. The new constant has zero mismatches at all five widths tested.

This section records the verification described for this finding. The script and its execution output are not included in this note.

## 5. Practical notes

### 5.1 Integer range

The largest product is approximately

$$
3328\cdot2^{11}\cdot2580335
\approx 1.76\times10^{13}.
$$

This requires a 64-bit multiply but fits comfortably in a 64-bit unsigned integer.

The implementation must ensure that the widening occurs before the left shift and multiplication; using a narrow intermediate can overflow before assignment to a wider destination. The expression shown in Section 1 is schematic and its C++ operand types must be chosen accordingly.

### 5.2 Constant-time considerations

The intended operation contains no division, data-dependent branch, or secret-indexed lookup. This removes those particular sources of data-dependent behavior from the arithmetic expression.

That observation alone does not prove the compiled implementation is constant-time on every target. Confirm that the compiler does not emit a variable-time 64-bit multiply on 32-bit cores, and inspect generated code for the supported compiler and architecture combinations.

### 5.3 Margin

The $d=11$ bound clears the limit by only about 1%. The proof is therefore tight. Any change to the constant, rounding offset, input range, or set of widths should be checked again with exhaustive testing before merging.

The constant should be treated as a derived value accompanied by a regression test, never as a magic number.

## 6. Scope and limits

This note covers only the compression multiplier constants.

The finding was checked with an independent script, not with the repository's own `test_poly_compress`, and the author had not compiled or run the `bug-tracer` source when preparing this note.

The other F0–F6 changes described in earlier work are outside this analysis. No weights or model parameters are involved.

The exactness result is limited to the stated input domain, modulus, rounding rule, and widths. It is not a claim that the complete ML-KEM implementation is conformant, secure, or constant-time.

---

**Copyright Lewis James Seals Jr. Do not remove.**
