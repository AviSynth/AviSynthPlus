// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// Amplify / AmplifydB / Normalize sample scaling (AVX2)
//
// The same formula as the C path in core/audio.cpp (round_saturate), lane by lane:
//   p = sample * factor (double); p = min(max(p, lo - 0.5), hi); y = p + (0.5 - lo); result = floor(y) + lo
// y is never negative, so the truncating conversion is the floor.
// The max/min between the multiply and the add keeps them apart: they cannot be fused into an FMA
// (this file is built with -mfma, MSVC VS2022+ with /fp:contract), the rounding is the same as on the
// C and the aarch64 paths.
//
// ISA file rule: only intrinsics and static helpers here, no std:: code and no external-linkage inline
// function (the linker could keep this file's AVX2 copy for the generic callers).

#include "amplify_avx2.h"

// Intrinsics base header + really required extension headers
#if defined(_MSC_VER)
#include <intrin.h> // MSVC
#else
#include <x86intrin.h> // GCC/MinGW/Clang/LLVM
#endif
#include <immintrin.h> // AVX2

// 4 int32 samples (16 bit values) -> 4 int32 results in the 16 bit range
static inline __m128i scale4_16(__m128i x, const double* f, __m256d vlo, __m256d vhi, __m256d voff, __m128i ilo)
{
  __m256d p = _mm256_mul_pd(_mm256_cvtepi32_pd(x), _mm256_load_pd(f));
  p = _mm256_min_pd(_mm256_max_pd(p, vlo), vhi);
  const __m128i t = _mm256_cvttpd_epi32(_mm256_add_pd(p, voff)); // 0..65535
  return _mm_add_epi32(t, ilo);
}

size_t scale_samples_int16_avx2(int16_t* samples, size_t n, const double* factors, size_t period)
{
  const __m256d vlo = _mm256_set1_pd(-32768.5);
  const __m256d vhi = _mm256_set1_pd(32767.0);
  const __m256d voff = _mm256_set1_pd(32768.5);
  const __m128i ilo = _mm_set1_epi32(-32768);
  const size_t nv = n & ~(size_t)15;
  size_t k = 0;
  for (size_t i = 0; i < nv; i += 16) {
    const __m256i a = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(samples + i)));
    const __m256i b = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(samples + i + 8)));
    const double* f = factors + k;
    const __m128i r0 = scale4_16(_mm256_castsi256_si128(a), f + 0, vlo, vhi, voff, ilo);
    const __m128i r1 = scale4_16(_mm256_extracti128_si256(a, 1), f + 4, vlo, vhi, voff, ilo);
    const __m128i r2 = scale4_16(_mm256_castsi256_si128(b), f + 8, vlo, vhi, voff, ilo);
    const __m128i r3 = scale4_16(_mm256_extracti128_si256(b, 1), f + 12, vlo, vhi, voff, ilo);
    // results are in range: the saturating packs only narrow
    _mm_storeu_si128(reinterpret_cast<__m128i*>(samples + i), _mm_packs_epi32(r0, r1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(samples + i + 8), _mm_packs_epi32(r2, r3));
    k += 16;
    if (k == period) k = 0;
  }
  return nv;
}

// 4 int32 samples -> 4 int32 results. floor(y) is 0..2^32-1, beyond int32: for y >= 2^31 subtract 2^31 first
// (exact there), truncate, then flip the sign bit back where it was not subtracted: floor(y) - 2^31 either way.
static inline __m128i scale4_32(__m128i x, const double* f, __m256d vlo, __m256d vhi, __m256d voff, __m256d v2p31)
{
  __m256d p = _mm256_mul_pd(_mm256_cvtepi32_pd(x), _mm256_load_pd(f));
  p = _mm256_min_pd(_mm256_max_pd(p, vlo), vhi);
  const __m256d y = _mm256_add_pd(p, voff); // 0 .. 2^32 - 0.5
  const __m256d big = _mm256_cmp_pd(y, v2p31, _CMP_GE_OQ);
  const __m128i t = _mm256_cvttpd_epi32(_mm256_sub_pd(y, _mm256_and_pd(big, v2p31))); // 0 .. 2^31 - 1
  // the 64 bit lane masks narrowed to 32 bit lanes: the low halves
  const __m256 bigs = _mm256_castpd_ps(big);
  const __m128i big32 = _mm_castps_si128(_mm_shuffle_ps(_mm256_castps256_ps128(bigs), _mm256_extractf128_ps(bigs, 1), _MM_SHUFFLE(2, 0, 2, 0)));
  return _mm_xor_si128(t, _mm_andnot_si128(big32, _mm_set1_epi32((int)0x80000000)));
}

size_t scale_samples_int32_avx2(int32_t* samples, size_t n, const double* factors, size_t period)
{
  const __m256d vlo = _mm256_set1_pd(-2147483648.5);
  const __m256d vhi = _mm256_set1_pd(2147483647.0);
  const __m256d voff = _mm256_set1_pd(2147483648.5);
  const __m256d v2p31 = _mm256_set1_pd(2147483648.0);
  const size_t nv = n & ~(size_t)15;
  size_t k = 0;
  for (size_t i = 0; i < nv; i += 16) {
    const double* f = factors + k;
    for (int j = 0; j < 16; j += 4) {
      const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(samples + i + j));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(samples + i + j), scale4_32(x, f + j, vlo, vhi, voff, v2p31));
    }
    k += 16;
    if (k == period) k = 0;
  }
  return nv;
}

// float: multiplied in double, rounded to float once; no saturation (only a conversion saturates)
size_t scale_samples_float_avx2(float* samples, size_t n, const double* factors, size_t period)
{
  const size_t nv = n & ~(size_t)15;
  size_t k = 0;
  for (size_t i = 0; i < nv; i += 16) {
    const double* f = factors + k;
    for (int j = 0; j < 16; j += 8) {
      const __m256 x = _mm256_loadu_ps(samples + i + j);
      const __m128 lo = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(x)), _mm256_load_pd(f + j)));
      const __m128 hi = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)), _mm256_load_pd(f + j + 4)));
      _mm256_storeu_ps(samples + i + j, _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1));
    }
    k += 16;
    if (k == period) k = 0;
  }
  return nv;
}
