// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// 16 bit float (IEEE 754 binary16, "half") <-> 32 bit float, scalar C.
// Samples are stored as uint16_t; all calculation is done in float (no half arithmetic).
// float -> half: round to nearest, ties to even, as x86 F16C (_mm_cvtps_ph, immediate 0) and AArch64 fcvtn
// do; overflow gives infinity, half subnormals are kept, NaN stays NaN (quiet, upper payload bits kept).
// half -> float is exact. The SIMD paths must give the same bits as these functions.
// Checked: bit-identical to x86 F16C for all 65536 halfs and all 2^32 float bit patterns, NaN payloads
// included (helper/float16/f16exact.cpp, 2026-12-06); AArch64 NEON fcvtl/fcvtn the same, under qemu with the
// default FPCR (helper/float16/neon_exact.cpp).
// FTZ/DAZ (MXCSR, FPCR) do not change the results: float_to_half works on the bits only, and the one
// float operation in half_to_float (subnormal half: mant * 2^-24) has a normal float input and result.
// Float subnormal inputs (below 2^-126) all round to a half zero, with or without DAZ.
//
// Linkage: static inline on purpose. These are included from files compiled with different instruction
// sets (SSE2, AVX2, NEON). With external linkage (plain inline) the linker keeps one copy for all of them
// (COMDAT folding), possibly the one compiled with AVX2 instructions, called from SSE2 code.

#ifndef AVS_FLOAT16_H
#define AVS_FLOAT16_H

#include <cstdint>
#include <cstring>

static inline float half_to_float(uint16_t h)
{
  const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  const uint32_t exp = (h >> 10) & 0x1F;
  const uint32_t mant = h & 0x3FF;
  uint32_t bits;
  if (exp == 0) {
    // zero or subnormal: the value is mant * 2^-24. mant has at most 10 bits and 2^-24 is a power of two,
    // so the float product is exact: no normalization loop or leading bit search needed.
    const float f = (float)mant * (1.0f / 16777216.0f);
    memcpy(&bits, &f, sizeof(bits));
    bits |= sign;
  }
  else if (exp == 31)
    bits = sign | 0x7F800000 | (mant << 13) | (mant ? 0x400000 : 0); // Inf; NaN made quiet
  else
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

static inline uint16_t float_to_half(float f)
{
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  const uint16_t sign = (uint16_t)((u >> 16) & 0x8000);
  uint32_t a = u & 0x7FFFFFFF;
  if (a >= 0x7F800000) // Inf or NaN
    return a > 0x7F800000 ? (uint16_t)(sign | 0x7E00 | ((a >> 13) & 0x3FF)) : (uint16_t)(sign | 0x7C00);
  if (a >= 0x477FF000) // 65520.0 and above: rounds to infinity (largest half is 65504)
    return (uint16_t)(sign | 0x7C00);
  // Round to nearest even without comparisons: add (halfway - 1) + (lowest kept bit), then shift.
  // remainder > halfway: carries; == halfway: carries only when the kept lowest bit is 1 (odd -> even);
  // < halfway: never carries (at most 2 * halfway - 1). A carry into the exponent field is right.
  if (a < 0x38800000) { // below 2^-14: half subnormal or zero
    if (a <= 0x33000000) // up to 2^-25: zero (2^-25 is the tie between 0 and 2^-24, even is 0)
      return sign;
    const uint32_t e = a >> 23;
    const uint32_t m = (a & 0x7FFFFF) | 0x800000;
    const uint32_t shift = 126 - e; // 14..24; result unit is 2^-24
    const uint32_t r = (m + ((1u << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift;
    return (uint16_t)(sign | r); // r == 0x400 is the smallest normal, encoded right
  }
  a -= (uint32_t)(127 - 15) << 23; // rebias the exponent
  const uint32_t r = (a + 0x0FFF + ((a >> 13) & 1)) >> 13;
  return (uint16_t)(sign | r);
}

#endif // AVS_FLOAT16_H
