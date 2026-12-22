// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// AVX2 chroma upsampling rows for the fused YUV -> packed RGB converter.
// Same integer arithmetic as the resizer's C reference (resize_h_c_planar, resize_v_c_planar):
//   out = clamp((sum(src * coeff) + rounder) >> FPScale), 16 bit: through the signed pivot.

#include <avs/config.h>
#include "convert_yuv_to_rgb_fused_avx2.h"
#include "../../filters/resample_functions.h"
#include "../convert_matrix.h"
#include <immintrin.h>
#include <cstdint>
#include <utility>

#if defined(GCC) || defined(CLANG)
#define AVX2_TARGET __attribute__((__target__("avx2")))
#else
#define AVX2_TARGET
#endif

// 16 consecutive samples as int16 (16 bit: minus 32768)
template<typename pixel_t, bool lessthan16bit>
AVX2_TARGET static AVS_FORCEINLINE __m256i load16_epi16(const pixel_t* p)
{
  if constexpr (sizeof(pixel_t) == 1)
    return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
  else {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    if constexpr (!lessthan16bit)
      v = _mm256_xor_si256(v, _mm256_set1_epi16(-32768)); // v - 32768 as int16
    return v;
  }
}

// sum over the taps of coeff[k] * sample(k) for 16 positions.
// get(k) gives the 16 samples of tap k as int16. Result: lo = positions 0-3, 8-11; hi = 4-7, 12-15 (int32).
template<typename Get>
AVX2_TARGET static AVS_FORCEINLINE void madd_taps(Get get, const short* coeff, int taps, __m256i& lo, __m256i& hi)
{
  int k = 0;
  for (; k + 1 < taps; k += 2) {
    const __m256i a = get(k);
    const __m256i b = get(k + 1);
    const __m256i c = _mm256_set1_epi32((int)(uint16_t)coeff[k] | ((int)coeff[k + 1] << 16));
    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), c));
    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), c));
  }
  if (k < taps) {
    const __m256i a = get(k);
    const __m256i z = _mm256_setzero_si256();
    const __m256i c = _mm256_set1_epi32((int)(uint16_t)coeff[k]);
    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, z), c));
    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, z), c));
  }
}

// rounding, shift, 16 bit pivot back; int32 lanes
template<typename pixel_t, bool lessthan16bit>
AVX2_TARGET static AVS_FORCEINLINE __m256i finish(__m256i v)
{
  constexpr int fp_bits = sizeof(pixel_t) == 1 ? FPScale8bits : FPScale16bits;
  int add = 1 << (fp_bits - 1);
  if constexpr (sizeof(pixel_t) == 2 && !lessthan16bit)
    add += 32768 << FPScale16bits;
  return _mm256_srai_epi32(_mm256_add_epi32(v, _mm256_set1_epi32(add)), fp_bits);
}

template<typename pixel_t, bool lessthan16bit>
AVX2_TARGET void fused_resize_v_row_avx2(pixel_t* dst, const pixel_t* const* rows, const short* coeff, int taps, int width, int limit)
{
  const __m256i vlimit = _mm256_set1_epi32(limit);
  const __m256i zero = _mm256_setzero_si256();
  for (int x = 0; x < width; x += 16) {
    __m256i lo = _mm256_setzero_si256(), hi = _mm256_setzero_si256();
    madd_taps([&](int k) { return load16_epi16<pixel_t, lessthan16bit>(rows[k] + x); }, coeff, taps, lo, hi);
    lo = finish<pixel_t, lessthan16bit>(lo);
    hi = finish<pixel_t, lessthan16bit>(hi);
    if constexpr (sizeof(pixel_t) == 1) {
      __m256i r = _mm256_packs_epi32(lo, hi);          // 0-15 in order, int16
      r = _mm256_packus_epi16(r, r);                    // 0-7 0-7 | 8-15 8-15
      r = _mm256_permute4x64_epi64(r, (0 << 0) | (2 << 2));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm256_castsi256_si128(r));
    }
    else {
      lo = _mm256_min_epi32(_mm256_max_epi32(lo, zero), vlimit);
      hi = _mm256_min_epi32(_mm256_max_epi32(hi, zero), vlimit);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), _mm256_packus_epi32(lo, hi)); // 0-15 in order
    }
  }
}

// 2x horizontal upsampling with T taps (even), whole blocks of 32 (8 bit) or 16 (16 bit) i from i_begin; returns the
// first i not done. The adjacent tap pairs (s[j], s[j+1]) come straight from overlapping loads: in the int16 view of
// the samples from s + k, the 32 bit lane d is (s[k + 2d], s[k + 2d + 1]), the pair of output i = 2d; from s + k + 1
// the pair of i = 2d + 1. No interleaving shuffles; the arithmetic is that of the generic loop below.
// D = o_odd - o_even when 0 (left/MPEG2 placement, the default) or 1 (center placement): the odd phase reuses the
// even loads; D = -1: own loads. Chosen once per call.
template<typename pixel_t, bool lessthan16bit, int T, int D>
AVX2_TARGET static int h_up2_pairs_avx2(pixel_t* dst, const pixel_t* src, int i_begin, int i_end,
  int o_even, int o_odd, const short* c_even, const short* c_odd, int limit)
{
  constexpr int NP = T / 2;
  constexpr int step = sizeof(pixel_t) == 1 ? 32 : 16;
  __m256i ce[NP], co[NP];
  for (int t = 0; t < NP; t++) {
    ce[t] = _mm256_set1_epi32((int)(uint16_t)c_even[2 * t] | ((int)c_even[2 * t + 1] << 16));
    co[t] = _mm256_set1_epi32((int)(uint16_t)c_odd[2 * t] | ((int)c_odd[2 * t + 1] << 16));
  }
  const int end = i_begin + (i_end - i_begin) / step * step;
  const __m256i zero = _mm256_setzero_si256();
  for (int i = i_begin; i < end; i += step) {
    const pixel_t* se = src + i + o_even;
    const pixel_t* so = src + i + o_odd;
    if constexpr (sizeof(pixel_t) == 1) {
      // per tap pair t, no arrays of loaded samples (MSVC kept such arrays on the stack when it did not unroll):
      // from se + k (k = 2t, 2t + 1) the int16 view gives the pairs of the even outputs 2d (k = 2t) and 2d + 1 (k = 2t + 1);
      // the odd phase reads from se + D (D >= 0) or its own so (D < 0)
      __m256i eel = zero, eeh = zero, eol = zero, eoh = zero, oel = zero, oeh = zero, ool = zero, ooh = zero;
      for (int t = 0; t < NP; t++) {
        const __m256i a8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(se + 2 * t));
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(se + 2 * t + 1));
        const __m256i al = _mm256_unpacklo_epi8(a8, zero);
        const __m256i ah = _mm256_unpackhi_epi8(a8, zero);
        const __m256i bl = _mm256_unpacklo_epi8(b8, zero);
        const __m256i bh = _mm256_unpackhi_epi8(b8, zero);
        eel = _mm256_add_epi32(eel, _mm256_madd_epi16(al, ce[t]));
        eeh = _mm256_add_epi32(eeh, _mm256_madd_epi16(ah, ce[t]));
        eol = _mm256_add_epi32(eol, _mm256_madd_epi16(bl, ce[t]));
        eoh = _mm256_add_epi32(eoh, _mm256_madd_epi16(bh, ce[t]));
        if constexpr (D == 0) {
          oel = _mm256_add_epi32(oel, _mm256_madd_epi16(al, co[t]));
          oeh = _mm256_add_epi32(oeh, _mm256_madd_epi16(ah, co[t]));
          ool = _mm256_add_epi32(ool, _mm256_madd_epi16(bl, co[t]));
          ooh = _mm256_add_epi32(ooh, _mm256_madd_epi16(bh, co[t]));
        }
        else if constexpr (D == 1) {
          const __m256i c8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(se + 2 * t + 2));
          oel = _mm256_add_epi32(oel, _mm256_madd_epi16(bl, co[t]));
          oeh = _mm256_add_epi32(oeh, _mm256_madd_epi16(bh, co[t]));
          ool = _mm256_add_epi32(ool, _mm256_madd_epi16(_mm256_unpacklo_epi8(c8, zero), co[t]));
          ooh = _mm256_add_epi32(ooh, _mm256_madd_epi16(_mm256_unpackhi_epi8(c8, zero), co[t]));
        }
        else {
          const __m256i p8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(so + 2 * t));
          const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(so + 2 * t + 1));
          oel = _mm256_add_epi32(oel, _mm256_madd_epi16(_mm256_unpacklo_epi8(p8, zero), co[t]));
          oeh = _mm256_add_epi32(oeh, _mm256_madd_epi16(_mm256_unpackhi_epi8(p8, zero), co[t]));
          ool = _mm256_add_epi32(ool, _mm256_madd_epi16(_mm256_unpacklo_epi8(q8, zero), co[t]));
          ooh = _mm256_add_epi32(ooh, _mm256_madd_epi16(_mm256_unpackhi_epi8(q8, zero), co[t]));
        }
      }
      auto fin = [](__m256i v) { return finish<uint8_t, true>(v); };
      // bytes per lane: Ee m0-3, Eo m0-3, Oe m0-3, Oo m0-3 (saturating packs = the 0..255 clamp)
      const __m256i bl = _mm256_packus_epi16(_mm256_packs_epi32(fin(eel), fin(eol)), _mm256_packs_epi32(fin(oel), fin(ool)));
      const __m256i bh = _mm256_packus_epi16(_mm256_packs_epi32(fin(eeh), fin(eoh)), _mm256_packs_epi32(fin(oeh), fin(ooh)));
      // output 4m..4m+3 = Ee, Oe, Eo, Oo of m
      const __m256i idx = _mm256_setr_epi8(0, 8, 4, 12, 1, 9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15,
        0, 8, 4, 12, 1, 9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15);
      const __m256i rl = _mm256_shuffle_epi8(bl, idx); // output bytes 0-15 | 32-47
      const __m256i rh = _mm256_shuffle_epi8(bh, idx); // 16-31 | 48-63
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i), _mm256_permute2x128_si256(rl, rh, 0x20));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i + 32), _mm256_permute2x128_si256(rl, rh, 0x31));
    }
    else {
      // per tap pair t, no arrays of loaded samples (see the 8 bit branch)
      __m256i ee = zero, eo = zero, oe = zero, oo = zero;
      for (int t = 0; t < NP; t++) {
        const __m256i a = load16_epi16<pixel_t, lessthan16bit>(se + 2 * t);
        const __m256i b = load16_epi16<pixel_t, lessthan16bit>(se + 2 * t + 1);
        ee = _mm256_add_epi32(ee, _mm256_madd_epi16(a, ce[t]));
        eo = _mm256_add_epi32(eo, _mm256_madd_epi16(b, ce[t]));
        if constexpr (D == 0) {
          oe = _mm256_add_epi32(oe, _mm256_madd_epi16(a, co[t]));
          oo = _mm256_add_epi32(oo, _mm256_madd_epi16(b, co[t]));
        }
        else if constexpr (D == 1) {
          oe = _mm256_add_epi32(oe, _mm256_madd_epi16(b, co[t]));
          oo = _mm256_add_epi32(oo, _mm256_madd_epi16(load16_epi16<pixel_t, lessthan16bit>(se + 2 * t + 2), co[t]));
        }
        else {
          oe = _mm256_add_epi32(oe, _mm256_madd_epi16(load16_epi16<pixel_t, lessthan16bit>(so + 2 * t), co[t]));
          oo = _mm256_add_epi32(oo, _mm256_madd_epi16(load16_epi16<pixel_t, lessthan16bit>(so + 2 * t + 1), co[t]));
        }
      }
      auto fin = [](__m256i v) { return finish<pixel_t, lessthan16bit>(v); };
      __m256i a = _mm256_packus_epi32(fin(ee), fin(eo)); // lane: Ee m(4), Eo m(4); clamps to 0..65535
      __m256i b = _mm256_packus_epi32(fin(oe), fin(oo));
      if constexpr (lessthan16bit) {
        const __m256i vlimit = _mm256_set1_epi16((short)limit);
        a = _mm256_min_epu16(a, vlimit);
        b = _mm256_min_epu16(b, vlimit);
      }
      const __m256i e = _mm256_unpacklo_epi16(a, b); // Ee Oe pairs
      const __m256i o = _mm256_unpackhi_epi16(a, b); // Eo Oo pairs
      const __m256i w0 = _mm256_unpacklo_epi32(e, o); // m0 m1 | m4 m5
      const __m256i w1 = _mm256_unpackhi_epi32(e, o); // m2 m3 | m6 m7
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i), _mm256_permute2x128_si256(w0, w1, 0x20));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i + 16), _mm256_permute2x128_si256(w0, w1, 0x31));
    }
  }
  return end;
}

template<typename pixel_t, bool lessthan16bit>
AVX2_TARGET void fused_resize_h_up2_avx2(pixel_t* dst, const pixel_t* src, int i_begin, int i_end,
  int o_even, int o_odd, const short* c_even, const short* c_odd, int taps, int limit)
{
  // dst[2i] = sum_k c_even[k] * src[i + o_even + k], dst[2i+1] the same with the odd phase; i_end - i_begin: multiple of 16
  constexpr int one = 1 << (sizeof(pixel_t) == 1 ? FPScale8bits : FPScale16bits);
  // Exact shortcuts of the same arithmetic (the coefficients sum to 'one', the 16 bit pivot cancels):
  //   (s * one + one/2) >> FP = s;  (a + b) * one/2 -> (a + b + 1) >> 1;  a * one/4 + b * 3one/4 -> (a + 3b + 2) >> 2
  auto store_pair = [&](int i, __m256i e, __m256i o) { // e, o: 32 bytes of 8 bit or 16 samples of 16 bit, i order
    if constexpr (sizeof(pixel_t) == 1) {
      e = _mm256_permute4x64_epi64(e, 0xD8); o = _mm256_permute4x64_epi64(o, 0xD8); // 64 bit halves 0 2 1 3
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i), _mm256_unpacklo_epi8(e, o));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i + 32), _mm256_unpackhi_epi8(e, o));
    }
    else {
      e = _mm256_permute4x64_epi64(e, 0xD8); o = _mm256_permute4x64_epi64(o, 0xD8);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i), _mm256_unpacklo_epi16(e, o));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i + 16), _mm256_unpackhi_epi16(e, o));
    }
  };
  constexpr int step = sizeof(pixel_t) == 1 ? 32 : 16; // source samples per 256 bit load
  auto ld = [](const pixel_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
  const bool dup = taps == 1 && c_even[0] == one && c_odd[0] == one;
  const bool left_bilinear = taps == 2 && c_even[0] == one && c_even[1] == 0 && c_odd[0] == one / 2 && c_odd[1] == one / 2;
  const bool center_bilinear = taps == 2 && (sizeof(pixel_t) == 1 || lessthan16bit) &&
    c_even[0] == one / 4 && c_even[1] == 3 * one / 4 && c_odd[0] == 3 * one / 4 && c_odd[1] == one / 4 && o_odd == o_even + 1;
  if (dup || left_bilinear || center_bilinear) {
    const int i_fast_end = i_begin + (i_end - i_begin) / step * step;
    for (int i = i_begin; i < i_fast_end; i += step) {
      __m256i e, o;
      if (dup) {
        e = ld(src + i + o_even);
        o = ld(src + i + o_odd);
      }
      else if (left_bilinear) {
        e = ld(src + i + o_even);
        if constexpr (sizeof(pixel_t) == 1) o = _mm256_avg_epu8(ld(src + i + o_odd), ld(src + i + o_odd + 1));
        else o = _mm256_avg_epu16(ld(src + i + o_odd), ld(src + i + o_odd + 1));
      }
      else {
        // even: (s[i+oe] + 3 s[i+oe+1] + 2) >> 2, odd: (3 s[i+oe+1] + s[i+oe+2] + 2) >> 2, in 16 bit lanes
        const pixel_t* q = src + i + o_even;
        if constexpr (sizeof(pixel_t) == 1) {
          const __m256i two = _mm256_set1_epi16(2);
          auto quarter = [&](const BYTE* p, int lohi) {
            const __m128i a8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * lohi));
            const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1 + 16 * lohi));
            const __m128i c8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 + 16 * lohi));
            const __m256i a = _mm256_cvtepu8_epi16(a8), b = _mm256_cvtepu8_epi16(b8), c = _mm256_cvtepu8_epi16(c8);
            const __m256i b3 = _mm256_add_epi16(_mm256_add_epi16(b, _mm256_add_epi16(b, b)), two);
            return std::make_pair(_mm256_srli_epi16(_mm256_add_epi16(b3, a), 2), _mm256_srli_epi16(_mm256_add_epi16(b3, c), 2));
          };
          const auto lo = quarter(q, 0), hi = quarter(q, 1); // 16 bit, i 0-15 and 16-31
          e = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo.first, hi.first), 0xD8);
          o = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo.second, hi.second), 0xD8);
        }
        else {
          const __m256i two = _mm256_set1_epi16(2);
          const __m256i a = ld(q), b = ld(q + 1), c = ld(q + 2);
          const __m256i b3 = _mm256_add_epi16(_mm256_add_epi16(b, _mm256_add_epi16(b, b)), two); // < 65536 up to 14 bits
          e = _mm256_srli_epi16(_mm256_add_epi16(b3, a), 2);
          o = _mm256_srli_epi16(_mm256_add_epi16(b3, c), 2);
        }
      }
      store_pair(i, e, o);
    }
    i_begin = i_fast_end; // the rest (a multiple of 16) below
  }
  if (taps == 4)
    i_begin = o_odd == o_even ? h_up2_pairs_avx2<pixel_t, lessthan16bit, 4, 0>(dst, src, i_begin, i_end, o_even, o_odd, c_even, c_odd, limit)
      : o_odd == o_even + 1 ? h_up2_pairs_avx2<pixel_t, lessthan16bit, 4, 1>(dst, src, i_begin, i_end, o_even, o_odd, c_even, c_odd, limit)
      : h_up2_pairs_avx2<pixel_t, lessthan16bit, 4, -1>(dst, src, i_begin, i_end, o_even, o_odd, c_even, c_odd, limit);
  else if (taps == 6)
    i_begin = o_odd == o_even ? h_up2_pairs_avx2<pixel_t, lessthan16bit, 6, 0>(dst, src, i_begin, i_end, o_even, o_odd, c_even, c_odd, limit)
      : o_odd == o_even + 1 ? h_up2_pairs_avx2<pixel_t, lessthan16bit, 6, 1>(dst, src, i_begin, i_end, o_even, o_odd, c_even, c_odd, limit)
      : h_up2_pairs_avx2<pixel_t, lessthan16bit, 6, -1>(dst, src, i_begin, i_end, o_even, o_odd, c_even, c_odd, limit);
  const __m256i vlimit = _mm256_set1_epi32(limit);
  const __m256i zero = _mm256_setzero_si256();
  for (int i = i_begin; i < i_end; i += 16) {
    __m256i elo = _mm256_setzero_si256(), ehi = _mm256_setzero_si256();
    __m256i olo = _mm256_setzero_si256(), ohi = _mm256_setzero_si256();
    const pixel_t* se = src + i + o_even;
    const pixel_t* so = src + i + o_odd;
    madd_taps([&](int k) { return load16_epi16<pixel_t, lessthan16bit>(se + k); }, c_even, taps, elo, ehi);
    madd_taps([&](int k) { return load16_epi16<pixel_t, lessthan16bit>(so + k); }, c_odd, taps, olo, ohi);
    elo = finish<pixel_t, lessthan16bit>(elo); ehi = finish<pixel_t, lessthan16bit>(ehi);
    olo = finish<pixel_t, lessthan16bit>(olo); ohi = finish<pixel_t, lessthan16bit>(ohi);
    if constexpr (sizeof(pixel_t) == 1) {
      __m256i e = _mm256_packs_epi32(elo, ehi); // i 0-15 in order, int16
      __m256i o = _mm256_packs_epi32(olo, ohi);
      const __m256i max8 = _mm256_set1_epi16(255);
      e = _mm256_min_epi16(_mm256_max_epi16(e, zero), max8);
      o = _mm256_min_epi16(_mm256_max_epi16(o, zero), max8);
      const __m256i r = _mm256_or_si256(e, _mm256_slli_epi16(o, 8)); // e0 o0 e1 o1 ...
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i), r);
    }
    else {
      elo = _mm256_min_epi32(_mm256_max_epi32(elo, zero), vlimit);
      ehi = _mm256_min_epi32(_mm256_max_epi32(ehi, zero), vlimit);
      olo = _mm256_min_epi32(_mm256_max_epi32(olo, zero), vlimit);
      ohi = _mm256_min_epi32(_mm256_max_epi32(ohi, zero), vlimit);
      const __m256i rlo = _mm256_or_si256(elo, _mm256_slli_epi32(olo, 16)); // i 0-3 | 8-11, e/o pairs
      const __m256i rhi = _mm256_or_si256(ehi, _mm256_slli_epi32(ohi, 16)); // i 4-7 | 12-15
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i), _mm256_permute2x128_si256(rlo, rhi, 0x20));      // i 0-7
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * i + 16), _mm256_permute2x128_si256(rlo, rhi, 0x31)); // i 8-15
    }
  }
}

template void fused_resize_v_row_avx2<uint8_t, true>(uint8_t*, const uint8_t* const*, const short*, int, int, int);
template void fused_resize_v_row_avx2<uint16_t, true>(uint16_t*, const uint16_t* const*, const short*, int, int, int);
template void fused_resize_v_row_avx2<uint16_t, false>(uint16_t*, const uint16_t* const*, const short*, int, int, int);
template void fused_resize_h_up2_avx2<uint8_t, true>(uint8_t*, const uint8_t*, int, int, int, int, const short*, const short*, int, int);
template void fused_resize_h_up2_avx2<uint16_t, true>(uint16_t*, const uint16_t*, int, int, int, int, const short*, const short*, int, int);
template void fused_resize_h_up2_avx2<uint16_t, false>(uint16_t*, const uint16_t*, int, int, int, int, const short*, const short*, int, int);
// 8 bit ignores lessthan16bit; the caller's runtime branch references both
template void fused_resize_v_row_avx2<uint8_t, false>(uint8_t*, const uint8_t* const*, const short*, int, int, int);
template void fused_resize_h_up2_avx2<uint8_t, false>(uint8_t*, const uint8_t*, int, int, int, int, const short*, const short*, int, int);

// YUV(A) 4:4:4 8 bit -> RGB32, the arithmetic of convert_yv24_to_rgb_c:
//   c = (m_y * (Y + offset_y) + m_u * (U - 128) + m_v * (V - 128) + 4096 + (offset_rgb << 13)) >> 13, clamped
// Channels in separate 16 bit lanes: (Y', U') pairs times (m_y, m_u) and (V', 1) pairs times (m_v, 4096) with madd;
// offset_rgb << 13 is a multiple of 1 << 13, so it is added after the shift.
// dstp: top row of the area (packed RGB is bottom-up, the first source row goes to the last row).
template<bool hasAlpha>
AVX2_TARGET void convert_yuv444_to_rgb32_avx2(BYTE* dstp, const BYTE* srcY, const BYTE* srcU, const BYTE* srcV, const BYTE* srcA,
  int dst_pitch, int pitchY, int pitchUV, int pitchA, int width, int height, const ConversionMatrix& m)
{
  dstp += (size_t)dst_pitch * (height - 1);
  auto pair = [](int lo, int hi) { return _mm256_set1_epi32((int)(uint16_t)lo | (hi << 16)); };
  const __m256i yu_b = pair(m.y_b, m.u_b), v1_b = pair(m.v_b, 4096);
  const __m256i yu_g = pair(m.y_g, m.u_g), v1_g = pair(m.v_g, 4096);
  const __m256i yu_r = pair(m.y_r, m.u_r), v1_r = pair(m.v_r, 4096);
  const __m256i offy = _mm256_set1_epi16((short)m.offset_y);
  const __m256i c128 = _mm256_set1_epi16(128);
  const __m256i one = _mm256_set1_epi16(1);
  const __m256i offrgb = _mm256_set1_epi16((short)m.offset_rgb);
  const __m256i alpha_ff = _mm256_set1_epi16(255);

  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x += 16) {
      const __m256i Y = _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcY + x))), offy);
      const __m256i U = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcU + x))), c128);
      const __m256i V = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcV + x))), c128);
      const __m256i yu_lo = _mm256_unpacklo_epi16(Y, U), yu_hi = _mm256_unpackhi_epi16(Y, U); // px 0-3|8-11, 4-7|12-15
      const __m256i v1_lo = _mm256_unpacklo_epi16(V, one), v1_hi = _mm256_unpackhi_epi16(V, one);
      auto channel = [&](__m256i cyu, __m256i cv1) {
        const __m256i lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(yu_lo, cyu), _mm256_madd_epi16(v1_lo, cv1)), 13);
        const __m256i hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(yu_hi, cyu), _mm256_madd_epi16(v1_hi, cv1)), 13);
        return _mm256_adds_epi16(_mm256_packs_epi32(lo, hi), offrgb); // px 0-15 in order, int16
      };
      const __m256i B = channel(yu_b, v1_b);
      const __m256i G = channel(yu_g, v1_g);
      const __m256i R = channel(yu_r, v1_r);
      __m256i A;
      if constexpr (hasAlpha)
        A = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcA + x)));
      else
        A = alpha_ff;
      const __m256i BG = _mm256_packus_epi16(B, G); // B0-7 G0-7 | B8-15 G8-15
      const __m256i RA = _mm256_packus_epi16(R, A);
      const __m256i bg = _mm256_unpacklo_epi8(BG, _mm256_srli_si256(BG, 8)); // B0 G0 .. B7 G7 | B8 G8 ..
      const __m256i ra = _mm256_unpacklo_epi8(RA, _mm256_srli_si256(RA, 8));
      const __m256i lo = _mm256_unpacklo_epi16(bg, ra); // px 0-3 | 8-11
      const __m256i hi = _mm256_unpackhi_epi16(bg, ra); // px 4-7 | 12-15
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dstp + x * 4), _mm256_permute2x128_si256(lo, hi, 0x20));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dstp + x * 4 + 32), _mm256_permute2x128_si256(lo, hi, 0x31));
    }
    dstp -= dst_pitch;
    srcY += pitchY;
    srcU += pitchUV;
    srcV += pitchUV;
    if constexpr (hasAlpha)
      srcA += pitchA;
  }
}

template void convert_yuv444_to_rgb32_avx2<false>(BYTE*, const BYTE*, const BYTE*, const BYTE*, const BYTE*, int, int, int, int, int, int, const ConversionMatrix&);
template void convert_yuv444_to_rgb32_avx2<true>(BYTE*, const BYTE*, const BYTE*, const BYTE*, const BYTE*, int, int, int, int, int, int, const ConversionMatrix&);

// One output row: chroma from the vertical resizer taps (the arithmetic of resize_v_c_planar, rounded and clamped to
// 8 bit as the 4:4:4 intermediate was), then the matrix as convert_yuv444_to_rgb32_avx2.
// taps == 1 with coefficient 1 << 14: the row itself. Writes width rounded up to 16 pixels.
// exact shortcuts of the 2 tap vertical arithmetic: (a + b + 1) >> 1 and (a + 3b + 2) >> 2
enum { V_GENERIC, V_AVG, V_QUARTER_A, V_QUARTER_B, V_ROW0, V_ROW1 };
static int vrow_mode(const short* c, int taps)
{
  constexpr int one = 1 << FPScale8bits;
  if (taps == 1) return c[0] == one ? (int)V_ROW0 : (int)V_GENERIC;
  if (taps != 2) return (int)V_GENERIC;
  if (c[0] == one / 2 && c[1] == one / 2) return (int)V_AVG;
  if (c[0] == one / 4 && c[1] == 3 * one / 4) return (int)V_QUARTER_B; // 3 * row1
  if (c[0] == 3 * one / 4 && c[1] == one / 4) return (int)V_QUARTER_A; // 3 * row0
  if (c[0] == one && c[1] == 0) return (int)V_ROW0;
  if (c[0] == 0 && c[1] == one) return (int)V_ROW1;
  return (int)V_GENERIC;
}

// 32 chroma samples of one output row as bytes, natural order (V_ROW0, V_ROW1, V_AVG only)
AVX2_TARGET static AVS_FORCEINLINE __m256i vrow_chroma8(const BYTE* const* rows, int mode, int x)
{
  const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[mode == V_ROW1 ? 1 : 0] + x));
  if (mode == V_AVG)
    return _mm256_avg_epu8(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[1] + x))); // (a + b + 1) >> 1
  return a;
}

// 32 chroma samples of one output row as int16 0..255: lo = pixels 0-7 | 16-23, hi = 8-15 | 24-31.
// The arithmetic of finish<uint8_t, true> and the clamp of the 8 bit intermediate.
AVX2_TARGET static AVS_FORCEINLINE void vrow_chroma16(const BYTE* const* rows, const short* coeff, int taps, int mode, int x,
  __m256i& lo, __m256i& hi)
{
  const __m256i zero = _mm256_setzero_si256();
  auto ld = [&](int k) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[k] + x)); };
  if (mode == V_ROW0 || mode == V_ROW1 || mode == V_AVG) {
    const __m256i a = vrow_chroma8(rows, mode, x);
    lo = _mm256_unpacklo_epi8(a, zero);
    hi = _mm256_unpackhi_epi8(a, zero);
    return;
  }
  if (mode == V_QUARTER_A || mode == V_QUARTER_B) {
    const __m256i a8 = ld(mode == V_QUARTER_A ? 0 : 1), b8 = ld(mode == V_QUARTER_A ? 1 : 0); // a: the 3/4 row
    const __m256i two = _mm256_set1_epi16(2);
    auto q = [&](__m256i a, __m256i b) {
      return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a, _mm256_add_epi16(a, a)), _mm256_add_epi16(b, two)), 2);
    };
    lo = q(_mm256_unpacklo_epi8(a8, zero), _mm256_unpacklo_epi8(b8, zero));
    hi = q(_mm256_unpackhi_epi8(a8, zero), _mm256_unpackhi_epi8(b8, zero));
    return;
  }
  const __m256i max8 = _mm256_set1_epi16(255);
  __m256i l0 = zero, l1 = zero, h0 = zero, h1 = zero;
  madd_taps([&](int k) { return _mm256_unpacklo_epi8(ld(k), zero); }, coeff, taps, l0, l1);
  madd_taps([&](int k) { return _mm256_unpackhi_epi8(ld(k), zero); }, coeff, taps, h0, h1);
  lo = _mm256_min_epi16(_mm256_max_epi16(_mm256_packs_epi32(finish<uint8_t, true>(l0), finish<uint8_t, true>(l1)), zero), max8);
  hi = _mm256_min_epi16(_mm256_max_epi16(_mm256_packs_epi32(finish<uint8_t, true>(h0), finish<uint8_t, true>(h1)), zero), max8);
}

// The row kernel with the shared luma term (see shared_y_matrix), 32 pixels per step.
// uv8: both chroma rows in a byte mode (V_ROW0, V_ROW1, V_AVG), the (U, V) pairs interleaved as bytes.
// The pixel order inside: register k of (Y, p) and (U, V) pairs holds pixels 4k..4k+3 | 16+4k..16+4k+3 (k < 2) or
// 8+4(k-2).. | 24+4(k-2).. (k >= 2); packs and packus give the natural order back, as in vpairs_to_rgb32_avx2.
template<bool hasAlpha, bool uv8>
AVX2_TARGET static void vtaps_sharedy_to_rgb32_avx2(BYTE* dstp, const BYTE* srcY, const BYTE* const* urows, const BYTE* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, int umode, int vmode, const BYTE* srcA, int width,
  const ConversionMatrix& m, const SharedYMatrix& sy, bool stream)
{
  auto pair = [](int lo, int hi) { return _mm256_set1_epi32((int)((uint32_t)(uint16_t)lo | ((uint32_t)(uint16_t)hi << 16))); };
  const __m256i cy = pair(m.y_b, sy.q);
  const __m256i uv_b = pair(m.u_b, m.v_b), uv_g = pair(m.u_g, m.v_g), uv_r = pair(m.u_r, m.v_r);
  const __m256i p8 = _mm256_set1_epi8((char)sy.p);
  const __m256i c128 = _mm256_set1_epi16(128);
  const __m256i zero = _mm256_setzero_si256();
  const int w16 = (width + 15) & ~15;

  for (int x = 0; x < w16; x += 32) {
    const __m256i y8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcY + x));
    const __m256i yp_a = _mm256_unpacklo_epi8(y8, p8), yp_b = _mm256_unpackhi_epi8(y8, p8);
    const __m256i yp[4] = { _mm256_unpacklo_epi8(yp_a, zero), _mm256_unpackhi_epi8(yp_a, zero),
      _mm256_unpacklo_epi8(yp_b, zero), _mm256_unpackhi_epi8(yp_b, zero) };
    __m256i uv[4];
    if constexpr (uv8) {
      const __m256i u8 = vrow_chroma8(urows, umode, x), v8 = vrow_chroma8(vrows, vmode, x);
      const __m256i a = _mm256_unpacklo_epi8(u8, v8), b = _mm256_unpackhi_epi8(u8, v8);
      uv[0] = _mm256_unpacklo_epi8(a, zero); uv[1] = _mm256_unpackhi_epi8(a, zero);
      uv[2] = _mm256_unpacklo_epi8(b, zero); uv[3] = _mm256_unpackhi_epi8(b, zero);
    }
    else {
      __m256i u_lo, u_hi, v_lo, v_hi;
      vrow_chroma16(urows, ucoeff, utaps, umode, x, u_lo, u_hi);
      vrow_chroma16(vrows, vcoeff, vtaps, vmode, x, v_lo, v_hi);
      uv[0] = _mm256_unpacklo_epi16(u_lo, v_lo); uv[1] = _mm256_unpackhi_epi16(u_lo, v_lo);
      uv[2] = _mm256_unpacklo_epi16(u_hi, v_hi); uv[3] = _mm256_unpackhi_epi16(u_hi, v_hi);
    }
    __m256i B[4], G[4], R[4];
    for (int k = 0; k < 4; k++) {
      const __m256i c = _mm256_sub_epi16(uv[k], c128);
      const __m256i yt = _mm256_madd_epi16(yp[k], cy);
      B[k] = _mm256_srai_epi32(_mm256_add_epi32(yt, _mm256_madd_epi16(c, uv_b)), 13);
      G[k] = _mm256_srai_epi32(_mm256_add_epi32(yt, _mm256_madd_epi16(c, uv_g)), 13);
      R[k] = _mm256_srai_epi32(_mm256_add_epi32(yt, _mm256_madd_epi16(c, uv_r)), 13);
    }
    const __m256i Bp = _mm256_packus_epi16(_mm256_packs_epi32(B[0], B[1]), _mm256_packs_epi32(B[2], B[3])); // pixels 0-31
    const __m256i Gp = _mm256_packus_epi16(_mm256_packs_epi32(G[0], G[1]), _mm256_packs_epi32(G[2], G[3]));
    const __m256i Rp = _mm256_packus_epi16(_mm256_packs_epi32(R[0], R[1]), _mm256_packs_epi32(R[2], R[3]));
    __m256i A;
    if constexpr (hasAlpha)
      A = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcA + x));
    else
      A = _mm256_set1_epi8(-1);
    const __m256i bg_lo = _mm256_unpacklo_epi8(Bp, Gp), bg_hi = _mm256_unpackhi_epi8(Bp, Gp); // 0-7 | 16-23, 8-15 | 24-31
    const __m256i ra_lo = _mm256_unpacklo_epi8(Rp, A), ra_hi = _mm256_unpackhi_epi8(Rp, A);
    const __m256i q0 = _mm256_unpacklo_epi16(bg_lo, ra_lo); // 0-3 | 16-19
    const __m256i q1 = _mm256_unpackhi_epi16(bg_lo, ra_lo); // 4-7 | 20-23
    const __m256i q2 = _mm256_unpacklo_epi16(bg_hi, ra_hi); // 8-11 | 24-27
    const __m256i q3 = _mm256_unpackhi_epi16(bg_hi, ra_hi); // 12-15 | 28-31
    __m256i* d = reinterpret_cast<__m256i*>(dstp + x * 4);
    const bool full = x + 32 <= w16;
    if (stream) {
      _mm256_stream_si256(d + 0, _mm256_permute2x128_si256(q0, q1, 0x20));
      _mm256_stream_si256(d + 1, _mm256_permute2x128_si256(q2, q3, 0x20));
      if (full) {
        _mm256_stream_si256(d + 2, _mm256_permute2x128_si256(q0, q1, 0x31));
        _mm256_stream_si256(d + 3, _mm256_permute2x128_si256(q2, q3, 0x31));
      }
    }
    else {
      _mm256_storeu_si256(d + 0, _mm256_permute2x128_si256(q0, q1, 0x20));
      _mm256_storeu_si256(d + 1, _mm256_permute2x128_si256(q2, q3, 0x20));
      if (full) {
        _mm256_storeu_si256(d + 2, _mm256_permute2x128_si256(q0, q1, 0x31));
        _mm256_storeu_si256(d + 3, _mm256_permute2x128_si256(q2, q3, 0x31));
      }
    }
  }
}

template<bool hasAlpha>
AVX2_TARGET void convert_yuv_vtaps_to_rgb32_avx2(BYTE* dstp, const BYTE* srcY, const BYTE* const* urows, const BYTE* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* srcA, int width, const ConversionMatrix& m, bool stream)
{
  {
    const SharedYMatrix sy = shared_y_matrix(m.y_b, m.y_g, m.y_r, m.offset_y, m.offset_rgb);
    if (sy.ok) {
      const int um = vrow_mode(ucoeff, utaps), vm = vrow_mode(vcoeff, vtaps);
      auto bytemode = [](int md) { return md == V_ROW0 || md == V_ROW1 || md == V_AVG; };
      if (bytemode(um) && bytemode(vm))
        vtaps_sharedy_to_rgb32_avx2<hasAlpha, true>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, srcA, width, m, sy, stream);
      else
        vtaps_sharedy_to_rgb32_avx2<hasAlpha, false>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, srcA, width, m, sy, stream);
      return;
    }
  }
  auto pair = [](int lo, int hi) { return _mm256_set1_epi32((int)(uint16_t)lo | (hi << 16)); };
  const __m256i yu_b = pair(m.y_b, m.u_b), v1_b = pair(m.v_b, 4096);
  const __m256i yu_g = pair(m.y_g, m.u_g), v1_g = pair(m.v_g, 4096);
  const __m256i yu_r = pair(m.y_r, m.u_r), v1_r = pair(m.v_r, 4096);
  const __m256i offy = _mm256_set1_epi16((short)m.offset_y);
  const __m256i c128 = _mm256_set1_epi16(128);
  const __m256i one = _mm256_set1_epi16(1);
  const __m256i offrgb = _mm256_set1_epi16((short)m.offset_rgb);
  const __m256i alpha_ff = _mm256_set1_epi16(255);
  const __m256i zero = _mm256_setzero_si256();
  const bool udirect = utaps == 1 && ucoeff[0] == (1 << FPScale8bits);
  const bool vdirect = vtaps == 1 && vcoeff[0] == (1 << FPScale8bits);

  const int umode = udirect ? (int)V_ROW0 : vrow_mode(ucoeff, utaps);
  const int vmode_v = vdirect ? (int)V_ROW0 : vrow_mode(vcoeff, vtaps);
  const __m256i two = _mm256_set1_epi16(2);
  auto load8 = [](const BYTE* p) { return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); };

  auto chroma = [&](const BYTE* const* rows, const short* coeff, int taps, int mode, int x) {
    switch (mode) {
    case V_ROW0: return load8(rows[0] + x);
    case V_ROW1: return load8(rows[1] + x);
    case V_AVG: return _mm256_avg_epu16(load8(rows[0] + x), load8(rows[1] + x));
    case V_QUARTER_A: { const __m256i a = load8(rows[0] + x);
      return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a, _mm256_add_epi16(a, a)), _mm256_add_epi16(load8(rows[1] + x), two)), 2); }
    case V_QUARTER_B: { const __m256i b = load8(rows[1] + x);
      return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(b, _mm256_add_epi16(b, b)), _mm256_add_epi16(load8(rows[0] + x), two)), 2); }
    default: break;
    }
    __m256i lo = _mm256_setzero_si256(), hi = _mm256_setzero_si256();
    madd_taps([&](int k) { return load16_epi16<uint8_t, true>(rows[k] + x); }, coeff, taps, lo, hi);
    const __m256i r = _mm256_packs_epi32(finish<uint8_t, true>(lo), finish<uint8_t, true>(hi));
    return _mm256_min_epi16(_mm256_max_epi16(r, zero), alpha_ff); // clamped to 0..255 as the 8 bit intermediate
  };

  for (int x = 0; x < width; x += 16) {
    const __m256i Y = _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcY + x))), offy);
    const __m256i U = _mm256_sub_epi16(chroma(urows, ucoeff, utaps, umode, x), c128);
    const __m256i V = _mm256_sub_epi16(chroma(vrows, vcoeff, vtaps, vmode_v, x), c128);
    const __m256i yu_lo = _mm256_unpacklo_epi16(Y, U), yu_hi = _mm256_unpackhi_epi16(Y, U);
    const __m256i v1_lo = _mm256_unpacklo_epi16(V, one), v1_hi = _mm256_unpackhi_epi16(V, one);
    auto channel = [&](__m256i cyu, __m256i cv1) {
      const __m256i lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(yu_lo, cyu), _mm256_madd_epi16(v1_lo, cv1)), 13);
      const __m256i hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(yu_hi, cyu), _mm256_madd_epi16(v1_hi, cv1)), 13);
      return _mm256_adds_epi16(_mm256_packs_epi32(lo, hi), offrgb);
    };
    const __m256i B = channel(yu_b, v1_b);
    const __m256i G = channel(yu_g, v1_g);
    const __m256i R = channel(yu_r, v1_r);
    __m256i A;
    if constexpr (hasAlpha)
      A = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcA + x)));
    else
      A = alpha_ff;
    const __m256i BG = _mm256_packus_epi16(B, G);
    const __m256i RA = _mm256_packus_epi16(R, A);
    const __m256i bg = _mm256_unpacklo_epi8(BG, _mm256_srli_si256(BG, 8));
    const __m256i ra = _mm256_unpacklo_epi8(RA, _mm256_srli_si256(RA, 8));
    const __m256i lo = _mm256_unpacklo_epi16(bg, ra);
    const __m256i hi = _mm256_unpackhi_epi16(bg, ra);
    if (stream) {
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dstp + x * 4), _mm256_permute2x128_si256(lo, hi, 0x20));
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dstp + x * 4 + 32), _mm256_permute2x128_si256(lo, hi, 0x31));
    }
    else {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dstp + x * 4), _mm256_permute2x128_si256(lo, hi, 0x20));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dstp + x * 4 + 32), _mm256_permute2x128_si256(lo, hi, 0x31));
    }
  }
}

template void convert_yuv_vtaps_to_rgb32_avx2<false>(BYTE*, const BYTE*, const BYTE* const*, const BYTE* const*, const short*, const short*, int, int, const BYTE*, int, const ConversionMatrix&, bool);
template void convert_yuv_vtaps_to_rgb32_avx2<true>(BYTE*, const BYTE*, const BYTE* const*, const BYTE* const*, const short*, const short*, int, int, const BYTE*, int, const ConversionMatrix&, bool);

AVX2_TARGET void build_vpair_row_avx2(BYTE* dst, const BYTE* a, const BYTE* b, int width)
{
  const __m256i zero = _mm256_setzero_si256();
  for (int x = 0; x < width; x += 32) {
    const __m256i A = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + x));
    const __m256i B = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + x));
    const __m256i lo = _mm256_unpacklo_epi8(A, B); // a0 b0 .. a7 b7 | a16 b16 .. a23 b23
    const __m256i hi = _mm256_unpackhi_epi8(A, B); // 8-15 | 24-31
    __m256i* d = reinterpret_cast<__m256i*>(dst + 4 * x);
    _mm256_store_si256(d + 0, _mm256_unpacklo_epi8(lo, zero)); // pixels 0-3 | 16-19, (a, b) int16 pairs
    _mm256_store_si256(d + 1, _mm256_unpackhi_epi8(lo, zero)); // 4-7 | 20-23
    _mm256_store_si256(d + 2, _mm256_unpacklo_epi8(hi, zero)); // 8-11 | 24-27
    _mm256_store_si256(d + 3, _mm256_unpackhi_epi8(hi, zero)); // 12-15 | 28-31
  }
}

// vertical taps from row pairs for 32 pixels: lo = pixels 0-7 | 16-23, hi = 8-15 | 24-31 (int16, 0..255);
// the arithmetic of finish<uint8_t, true> and the clamp of the 8 bit intermediate. N: pair count (0: runtime n)
template<int N>
AVX2_TARGET static AVS_FORCEINLINE void vpair_chroma(const BYTE* const* pairs, const __m256i* c, int n, int x, __m256i& lo, __m256i& hi)
{
  const int cnt = N ? N : n;
  __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
  for (int t = 0; t < cnt; t++) {
    const __m256i* q = reinterpret_cast<const __m256i*>(pairs[t] + 4 * x);
    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_load_si256(q + 0), c[t]));
    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_load_si256(q + 1), c[t]));
    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_load_si256(q + 2), c[t]));
    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_load_si256(q + 3), c[t]));
  }
  const __m256i rnd = _mm256_set1_epi32(1 << (FPScale8bits - 1));
  a0 = _mm256_srai_epi32(_mm256_add_epi32(a0, rnd), FPScale8bits);
  a1 = _mm256_srai_epi32(_mm256_add_epi32(a1, rnd), FPScale8bits);
  a2 = _mm256_srai_epi32(_mm256_add_epi32(a2, rnd), FPScale8bits);
  a3 = _mm256_srai_epi32(_mm256_add_epi32(a3, rnd), FPScale8bits);
  const __m256i max8 = _mm256_set1_epi16(255);
  lo = _mm256_min_epu16(_mm256_packus_epi32(a0, a1), max8); // 0..255 as the clamped 8 bit intermediate
  hi = _mm256_min_epu16(_mm256_packus_epi32(a2, a3), max8);
}

template<bool hasAlpha, int N>
AVX2_TARGET static void vpairs_to_rgb32_avx2(BYTE* dstp, const BYTE* srcY, const BYTE* const* upairs, const BYTE* const* vpairs,
  const __m256i* uc, const __m256i* vc, int un, int vn, const BYTE* srcA, int width, const ConversionMatrix& m, bool stream)
{
  auto pair = [](int lo, int hi) { return _mm256_set1_epi32((int)(uint16_t)lo | (hi << 16)); };
  const __m256i yu_b = pair(m.y_b, m.u_b), v1_b = pair(m.v_b, 4096);
  const __m256i yu_g = pair(m.y_g, m.u_g), v1_g = pair(m.v_g, 4096);
  const __m256i yu_r = pair(m.y_r, m.u_r), v1_r = pair(m.v_r, 4096);
  const __m256i offy = _mm256_set1_epi16((short)m.offset_y);
  const __m256i c128 = _mm256_set1_epi16(128);
  const __m256i one = _mm256_set1_epi16(1);
  const __m256i offrgb = _mm256_set1_epi16((short)m.offset_rgb);
  const __m256i zero = _mm256_setzero_si256();
  const int w16 = (width + 15) & ~15;

  // the matrix of convert_yuv444_to_rgb32_avx2 for 16 pixels (int16 lanes, any order)
  auto matrix16 = [&](__m256i Y, __m256i U, __m256i V, __m256i& B, __m256i& G, __m256i& R) {
    const __m256i yu_lo = _mm256_unpacklo_epi16(Y, U), yu_hi = _mm256_unpackhi_epi16(Y, U);
    const __m256i v1_lo = _mm256_unpacklo_epi16(V, one), v1_hi = _mm256_unpackhi_epi16(V, one);
    auto channel = [&](__m256i cyu, __m256i cv1) {
      const __m256i lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(yu_lo, cyu), _mm256_madd_epi16(v1_lo, cv1)), 13);
      const __m256i hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(yu_hi, cyu), _mm256_madd_epi16(v1_hi, cv1)), 13);
      return _mm256_adds_epi16(_mm256_packs_epi32(lo, hi), offrgb);
    };
    B = channel(yu_b, v1_b);
    G = channel(yu_g, v1_g);
    R = channel(yu_r, v1_r);
  };

  for (int x = 0; x < w16; x += 32) {
    __m256i u_lo, u_hi, v_lo, v_hi;
    vpair_chroma<N>(upairs, uc, un, x, u_lo, u_hi);
    vpair_chroma<N>(vpairs, vc, vn, x, v_lo, v_hi);
    const __m256i y8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcY + x));
    const __m256i y_lo = _mm256_add_epi16(_mm256_unpacklo_epi8(y8, zero), offy); // 0-7 | 16-23
    const __m256i y_hi = _mm256_add_epi16(_mm256_unpackhi_epi8(y8, zero), offy); // 8-15 | 24-31
    __m256i B_lo, G_lo, R_lo, B_hi, G_hi, R_hi;
    matrix16(y_lo, _mm256_sub_epi16(u_lo, c128), _mm256_sub_epi16(v_lo, c128), B_lo, G_lo, R_lo);
    matrix16(y_hi, _mm256_sub_epi16(u_hi, c128), _mm256_sub_epi16(v_hi, c128), B_hi, G_hi, R_hi);
    const __m256i B = _mm256_packus_epi16(B_lo, B_hi); // pixels 0-31 in order
    const __m256i G = _mm256_packus_epi16(G_lo, G_hi);
    const __m256i R = _mm256_packus_epi16(R_lo, R_hi);
    __m256i A;
    if constexpr (hasAlpha)
      A = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcA + x));
    else
      A = _mm256_set1_epi8(-1);
    const __m256i bg_lo = _mm256_unpacklo_epi8(B, G), bg_hi = _mm256_unpackhi_epi8(B, G); // 0-7 | 16-23, 8-15 | 24-31
    const __m256i ra_lo = _mm256_unpacklo_epi8(R, A), ra_hi = _mm256_unpackhi_epi8(R, A);
    const __m256i q0 = _mm256_unpacklo_epi16(bg_lo, ra_lo); // 0-3 | 16-19
    const __m256i q1 = _mm256_unpackhi_epi16(bg_lo, ra_lo); // 4-7 | 20-23
    const __m256i q2 = _mm256_unpacklo_epi16(bg_hi, ra_hi); // 8-11 | 24-27
    const __m256i q3 = _mm256_unpackhi_epi16(bg_hi, ra_hi); // 12-15 | 28-31
    __m256i* d = reinterpret_cast<__m256i*>(dstp + x * 4);
    const bool full = x + 32 <= w16;
    if (stream) {
      _mm256_stream_si256(d + 0, _mm256_permute2x128_si256(q0, q1, 0x20));
      _mm256_stream_si256(d + 1, _mm256_permute2x128_si256(q2, q3, 0x20));
      if (full) {
        _mm256_stream_si256(d + 2, _mm256_permute2x128_si256(q0, q1, 0x31));
        _mm256_stream_si256(d + 3, _mm256_permute2x128_si256(q2, q3, 0x31));
      }
    }
    else {
      _mm256_storeu_si256(d + 0, _mm256_permute2x128_si256(q0, q1, 0x20));
      _mm256_storeu_si256(d + 1, _mm256_permute2x128_si256(q2, q3, 0x20));
      if (full) {
        _mm256_storeu_si256(d + 2, _mm256_permute2x128_si256(q0, q1, 0x31));
        _mm256_storeu_si256(d + 3, _mm256_permute2x128_si256(q2, q3, 0x31));
      }
    }
  }
}

template<bool hasAlpha>
AVX2_TARGET void convert_yuv_vpairs_to_rgb32_avx2(BYTE* dstp, const BYTE* srcY, const BYTE* const* upairs, const BYTE* const* vpairs,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* srcA, int width, const ConversionMatrix& m, bool stream)
{
  __m256i uc[8], vc[8];
  const int un = (utaps + 1) / 2, vn = (vtaps + 1) / 2;
  for (int t = 0; t < un; t++)
    uc[t] = _mm256_set1_epi32((int)(uint16_t)ucoeff[2 * t] | ((2 * t + 1 < utaps ? (int)ucoeff[2 * t + 1] : 0) << 16));
  for (int t = 0; t < vn; t++)
    vc[t] = _mm256_set1_epi32((int)(uint16_t)vcoeff[2 * t] | ((2 * t + 1 < vtaps ? (int)vcoeff[2 * t + 1] : 0) << 16));
  if (un == 2 && vn == 2) // 3 or 4 taps (bicubic)
    vpairs_to_rgb32_avx2<hasAlpha, 2>(dstp, srcY, upairs, vpairs, uc, vc, 2, 2, srcA, width, m, stream);
  else if (un == 3 && vn == 3) // 5 or 6 taps (lanczos, spline36)
    vpairs_to_rgb32_avx2<hasAlpha, 3>(dstp, srcY, upairs, vpairs, uc, vc, 3, 3, srcA, width, m, stream);
  else
    vpairs_to_rgb32_avx2<hasAlpha, 0>(dstp, srcY, upairs, vpairs, uc, vc, un, vn, srcA, width, m, stream);
}

template void convert_yuv_vpairs_to_rgb32_avx2<false>(BYTE*, const BYTE*, const BYTE* const*, const BYTE* const*, const short*, const short*, int, int, const BYTE*, int, const ConversionMatrix&, bool);
template void convert_yuv_vpairs_to_rgb32_avx2<true>(BYTE*, const BYTE*, const BYTE* const*, const BYTE* const*, const short*, const short*, int, int, const BYTE*, int, const ConversionMatrix&, bool);

// Above 8 bits, one output row: chroma from the vertical resizer taps (16 bit arithmetic of resize_v_c_planar), then
// the float matrix workflow of convert_yuv_to_planarrgb_avx2 to 8 bit (full range RGB output: BITCONV_INT_FULL):
//   in: Y + offset_in, U - half, V - half as float; out = fma(cv, V, fma(cu, U, fma(cy, Y, off)));
//   int = cvtt(out + 0.5), packus_epi32 then packus_epi16, as that kernel does.
// a8: alpha row already in 8 bit (nullptr: 255). Writes width rounded up to 16 pixels.
template<bool lessthan16bit, bool hasAlpha, int NPG>
AVX2_TARGET static void yuv16_vtaps_rgb32_avx2_impl(BYTE* dstp, const uint16_t* srcY, const uint16_t* const* urows, const uint16_t* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* a8, int width, const FusedFloatMatrix& fm, int bits, bool stream)
{
  static constexpr int one = 1 << FPScale16bits; // static: used in a capture-less lambda (VS 18 rejects a plain local)
  const int limit = (1 << bits) - 1;
  const __m256i vlimit16 = _mm256_set1_epi16((short)limit);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i half = _mm256_set1_epi16((short)(1 << (bits - 1)));
  const __m256i offset_in = _mm256_set1_epi32(fm.offset_in);
  const __m256 cy_g = _mm256_set1_ps(fm.y_g), cu_g = _mm256_set1_ps(fm.u_g), cv_g = _mm256_set1_ps(fm.v_g);
  const __m256 cy_b = _mm256_set1_ps(fm.y_b), cu_b = _mm256_set1_ps(fm.u_b), cv_b = _mm256_set1_ps(fm.v_b);
  const __m256 cy_r = _mm256_set1_ps(fm.y_r), cu_r = _mm256_set1_ps(fm.u_r), cv_r = _mm256_set1_ps(fm.v_r);
  const __m256 off = _mm256_set1_ps(fm.offset_out);
  const __m256 rounder = _mm256_set1_ps(0.5f);
  const __m256i alpha_ff = _mm256_set1_epi16(255);
  const __m256i two = _mm256_set1_epi16(2);

  enum { V_GENERIC, V_AVG, V_QUARTER_A, V_QUARTER_B, V_ROW0, V_ROW1 };
  auto vmode = [](const short* c, int taps) {
    if (taps == 1 && c[0] == one) return (int)V_ROW0;
    if (taps != 2) return (int)V_GENERIC;
    if (c[0] == one / 2 && c[1] == one / 2) return (int)V_AVG;
    if (lessthan16bit && c[0] == one / 4 && c[1] == 3 * one / 4) return (int)V_QUARTER_B;
    if (lessthan16bit && c[0] == 3 * one / 4 && c[1] == one / 4) return (int)V_QUARTER_A;
    if (c[0] == one && c[1] == 0) return (int)V_ROW0;
    if (c[0] == 0 && c[1] == one) return (int)V_ROW1;
    return (int)V_GENERIC;
  };
  const int um = vmode(ucoeff, utaps), vm = vmode(vcoeff, vtaps);
  auto ld = [](const uint16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
  // generic taps: the row pointers and the coefficient pairs once per row, not in every step (MSVC reloaded the
  // pointers and rebuilt each pair per step). An odd last tap: coefficient 0 with a copy of the last row, adds 0.
  const uint16_t* ur[17];
  const uint16_t* vr[17];
  __m256i ucp[8], vcp[8];
  auto prep = [](const uint16_t* const* rows, const short* c, int taps, const uint16_t** r, __m256i* cp) {
    for (int k = 0; k < taps; k++) r[k] = rows[k];
    r[taps] = rows[taps - 1];
    for (int t = 0; 2 * t < taps; t++)
      cp[t] = _mm256_set1_epi32((int)((uint32_t)(uint16_t)c[2 * t] | ((uint32_t)(uint16_t)(2 * t + 1 < taps ? c[2 * t + 1] : 0) << 16)));
    return (taps + 1) / 2;
  };
  const int unp = prep(urows, ucoeff, utaps, ur, ucp), vnp = prep(vrows, vcoeff, vtaps, vr, vcp);
  // NPG > 0: both planes take the generic taps with NPG pairs (4:2:0 bicubic: 2, spline36: 3): the pairs written
  // out with constant indexes, no mode test and no tap loop in the pixel loop (MSVC kept both per step)
  auto chroma_fixed = [&](const uint16_t* const* rows, const __m256i* cp, int x) {
    __m256i lo = zero, hi = zero;
    auto pair = [&](const uint16_t* ra, const uint16_t* rb, __m256i c) {
      const __m256i a = load16_epi16<uint16_t, lessthan16bit>(ra + x);
      const __m256i b = load16_epi16<uint16_t, lessthan16bit>(rb + x);
      lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), c));
      hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), c));
    };
    pair(rows[0], rows[1], cp[0]);
    pair(rows[2], rows[3], cp[1]);
    if constexpr (NPG == 3) pair(rows[4], rows[5], cp[2]);
    const __m256i r = _mm256_packus_epi32(finish<uint16_t, lessthan16bit>(lo), finish<uint16_t, lessthan16bit>(hi));
    return lessthan16bit ? _mm256_min_epu16(r, vlimit16) : r;
  };
  auto chroma = [&](const uint16_t* const* rows, const __m256i* cp, int np, int mode, int x) {
    switch (mode) {
    case V_ROW0: return ld(rows[0] + x);
    case V_ROW1: return ld(rows[1] + x);
    case V_AVG: return _mm256_avg_epu16(ld(rows[0] + x), ld(rows[1] + x));
    case V_QUARTER_A: { const __m256i a = ld(rows[0] + x);
      return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a, _mm256_add_epi16(a, a)), _mm256_add_epi16(ld(rows[1] + x), two)), 2); }
    case V_QUARTER_B: { const __m256i b = ld(rows[1] + x);
      return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(b, _mm256_add_epi16(b, b)), _mm256_add_epi16(ld(rows[0] + x), two)), 2); }
    default: break;
    }
    __m256i lo = _mm256_setzero_si256(), hi = _mm256_setzero_si256();
    for (int t = 0; t < np; t++) {
      const __m256i a = load16_epi16<uint16_t, lessthan16bit>(rows[2 * t] + x);
      const __m256i b = load16_epi16<uint16_t, lessthan16bit>(rows[2 * t + 1] + x);
      lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), cp[t]));
      hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), cp[t]));
    }
    lo = finish<uint16_t, lessthan16bit>(lo);
    hi = finish<uint16_t, lessthan16bit>(hi);
    const __m256i r = _mm256_packus_epi32(lo, hi); // clamps below 0 and above 65535
    return lessthan16bit ? _mm256_min_epu16(r, vlimit16) : r;
  };
  auto to_float_chroma = [&](__m256i c, __m256& f_lo, __m256& f_hi) {
    c = _mm256_sub_epi16(c, half);
    const __m256i sign = _mm256_srai_epi16(c, 15);
    f_lo = _mm256_cvtepi32_ps(_mm256_unpacklo_epi16(c, sign));
    f_hi = _mm256_cvtepi32_ps(_mm256_unpackhi_epi16(c, sign));
  };

  for (int x = 0; x < width; x += 16) {
    const __m256i Y = ld(srcY + x);
    const __m256 y_lo = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_unpacklo_epi16(Y, zero), offset_in)); // px 0-3 | 8-11
    const __m256 y_hi = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_unpackhi_epi16(Y, zero), offset_in)); // px 4-7 | 12-15
    __m256 u_lo, u_hi, v_lo, v_hi;
    if constexpr (NPG > 0) {
      to_float_chroma(chroma_fixed(ur, ucp, x), u_lo, u_hi);
      to_float_chroma(chroma_fixed(vr, vcp, x), v_lo, v_hi);
    }
    else {
      to_float_chroma(chroma(ur, ucp, unp, um, x), u_lo, u_hi);
      to_float_chroma(chroma(vr, vcp, vnp, vm, x), v_lo, v_hi);
    }
    auto channel = [&](__m256 cy, __m256 cu, __m256 cv) {
      const __m256 o_lo = _mm256_fmadd_ps(cv, v_lo, _mm256_fmadd_ps(cu, u_lo, _mm256_fmadd_ps(cy, y_lo, off)));
      const __m256 o_hi = _mm256_fmadd_ps(cv, v_hi, _mm256_fmadd_ps(cu, u_hi, _mm256_fmadd_ps(cy, y_hi, off)));
      const __m256i i_lo = _mm256_cvttps_epi32(_mm256_add_ps(o_lo, rounder));
      const __m256i i_hi = _mm256_cvttps_epi32(_mm256_add_ps(o_hi, rounder));
      return _mm256_packus_epi32(i_lo, i_hi); // px 0-15 in order, uint16 (as the planar kernel)
    };
    const __m256i G = channel(cy_g, cu_g, cv_g);
    const __m256i B = channel(cy_b, cu_b, cv_b);
    const __m256i R = channel(cy_r, cu_r, cv_r);
    __m256i A;
    if constexpr (hasAlpha)
      A = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a8 + x)));
    else
      A = alpha_ff;
    const __m256i BG = _mm256_packus_epi16(B, G); // B0-7 G0-7 | B8-15 G8-15
    const __m256i RA = _mm256_packus_epi16(R, A);
    const __m256i bg = _mm256_unpacklo_epi8(BG, _mm256_srli_si256(BG, 8));
    const __m256i ra = _mm256_unpacklo_epi8(RA, _mm256_srli_si256(RA, 8));
    const __m256i lo = _mm256_unpacklo_epi16(bg, ra);
    const __m256i hi = _mm256_unpackhi_epi16(bg, ra);
    if (stream) {
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dstp + x * 4), _mm256_permute2x128_si256(lo, hi, 0x20));
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dstp + x * 4 + 32), _mm256_permute2x128_si256(lo, hi, 0x31));
    }
    else {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dstp + x * 4), _mm256_permute2x128_si256(lo, hi, 0x20));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dstp + x * 4 + 32), _mm256_permute2x128_si256(lo, hi, 0x31));
    }
  }
}

template<bool lessthan16bit, bool hasAlpha>
AVX2_TARGET void convert_yuv16_vtaps_to_rgb32_avx2(BYTE* dstp, const uint16_t* srcY, const uint16_t* const* urows, const uint16_t* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* a8, int width, const FusedFloatMatrix& fm, int bits, bool stream)
{
  const bool generic = utaps >= 3 && vtaps >= 3; // 3 or more taps: always the generic path (shortcuts are for 1-2 taps)
  const int np = (utaps + 1) / 2;
  if (generic && np == (vtaps + 1) / 2 && (np == 2 || np == 3)) {
    if (np == 2) yuv16_vtaps_rgb32_avx2_impl<lessthan16bit, hasAlpha, 2>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, a8, width, fm, bits, stream);
    else yuv16_vtaps_rgb32_avx2_impl<lessthan16bit, hasAlpha, 3>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, a8, width, fm, bits, stream);
    return;
  }
  yuv16_vtaps_rgb32_avx2_impl<lessthan16bit, hasAlpha, 0>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, a8, width, fm, bits, stream);
}

#define INST16(LT, A) template void convert_yuv16_vtaps_to_rgb32_avx2<LT, A>(BYTE*, const uint16_t*, const uint16_t* const*, const uint16_t* const*, \
  const short*, const short*, int, int, const BYTE*, int, const FusedFloatMatrix&, int, bool);
INST16(true, false) INST16(true, true) INST16(false, false) INST16(false, true)
#undef INST16
