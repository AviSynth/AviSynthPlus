// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// AVX-512 (F, BW, DQ, VL) kernels of the fused YUV -> packed RGB converter.
// The arithmetic is lane by lane the one of the AVX2 kernels (convert_yuv_to_rgb_fused_avx2.cpp), so the output is
// the same; 32 pixels per step, masked stores at the end of the row.

#include <avs/config.h>
#include "../../filters/intel/check_avx512.h" // compiler avx512 directives check
#include "convert_yuv_to_rgb_fused_avx2.h"
#include "convert_yuv_to_rgb_fused_avx512.h"
#include "../../filters/resample_functions.h"
#include "../convert_matrix.h"
#include <immintrin.h>
#include <cstdint>
#include <utility>

// 32 consecutive samples as int16 (16 bit: minus 32768)
template<typename pixel_t, bool lessthan16bit>
static AVS_FORCEINLINE __m512i load32_epi16(const pixel_t* p)
{
  if constexpr (sizeof(pixel_t) == 1)
    return _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
  else {
    __m512i v = _mm512_loadu_si512(p);
    if constexpr (!lessthan16bit)
      v = _mm512_xor_si512(v, _mm512_set1_epi16(-32768));
    return v;
  }
}

// lo: positions 8j..8j+3, hi: 8j+4..8j+7 of each 128 bit lane j (int32)
template<typename Get>
static AVS_FORCEINLINE void madd_taps512(Get get, const short* coeff, int taps, __m512i& lo, __m512i& hi)
{
  int k = 0;
  for (; k + 1 < taps; k += 2) {
    const __m512i a = get(k);
    const __m512i b = get(k + 1);
    const __m512i c = _mm512_set1_epi32((int)(uint16_t)coeff[k] | ((int)coeff[k + 1] << 16));
    lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a, b), c));
    hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a, b), c));
  }
  if (k < taps) {
    const __m512i a = get(k);
    const __m512i z = _mm512_setzero_si512();
    const __m512i c = _mm512_set1_epi32((int)(uint16_t)coeff[k]);
    lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a, z), c));
    hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a, z), c));
  }
}

template<typename pixel_t, bool lessthan16bit>
static AVS_FORCEINLINE __m512i finish512(__m512i v)
{
  constexpr int fp_bits = sizeof(pixel_t) == 1 ? FPScale8bits : FPScale16bits;
  int add = 1 << (fp_bits - 1);
  if constexpr (sizeof(pixel_t) == 2 && !lessthan16bit)
    add += 32768 << FPScale16bits;
  return _mm512_srai_epi32(_mm512_add_epi32(v, _mm512_set1_epi32(add)), fp_bits);
}

// B, G, R, A: 32 int16 each, pixel order -> 128 bytes BGRA; n: valid pixels (< 32: masked)
static AVS_FORCEINLINE void store_bgra32(BYTE* dstp, __m512i B, __m512i G, __m512i R, __m512i A, int n, bool stream)
{
  const __m512i BG = _mm512_packus_epi16(B, G); // lane j: B 8j..8j+7, G 8j..8j+7
  const __m512i RA = _mm512_packus_epi16(R, A);
  const __m512i bg = _mm512_unpacklo_epi8(BG, _mm512_bsrli_epi128(BG, 8));
  const __m512i ra = _mm512_unpacklo_epi8(RA, _mm512_bsrli_epi128(RA, 8));
  const __m512i lo = _mm512_unpacklo_epi16(bg, ra); // lane j: px 8j..8j+3
  const __m512i hi = _mm512_unpackhi_epi16(bg, ra); // lane j: px 8j+4..8j+7
  const __m512i out0 = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), hi); // px 0-15
  const __m512i out1 = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), hi); // px 16-31
  if (n >= 32) {
    if (stream) {
      _mm512_stream_si512(reinterpret_cast<__m512i*>(dstp), out0);
      _mm512_stream_si512(reinterpret_cast<__m512i*>(dstp + 64), out1);
    }
    else {
      _mm512_storeu_si512(dstp, out0);
      _mm512_storeu_si512(dstp + 64, out1);
    }
  }
  else {
    const __mmask16 m0 = (__mmask16)(n >= 16 ? 0xFFFF : (1u << n) - 1);
    const __mmask16 m1 = (__mmask16)(n <= 16 ? 0 : (1u << (n - 16)) - 1);
    _mm512_mask_storeu_epi32(dstp, m0, out0);
    if (m1) _mm512_mask_storeu_epi32(dstp + 64, m1, out1);
  }
}

// 4 x 64 bytes of BGRA, pixels 0-63 of a step; n: valid pixels (< 64: masked). Four plain arguments, no array:
// with an indexed out[4] array MSVC wrote all four vectors to the stack in every step.
static AVS_FORCEINLINE void store_bgra64(BYTE* d, __m512i o0, __m512i o1, __m512i o2, __m512i o3, int n, bool stream)
{
  if (n >= 64) {
    if (stream) {
      _mm512_stream_si512(reinterpret_cast<__m512i*>(d), o0);
      _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 64), o1);
      _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 128), o2);
      _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 192), o3);
    }
    else {
      _mm512_storeu_si512(d, o0);
      _mm512_storeu_si512(d + 64, o1);
      _mm512_storeu_si512(d + 128, o2);
      _mm512_storeu_si512(d + 192, o3);
    }
    return;
  }
  auto part = [&](int k, __m512i v) {
    const int nk = n - 16 * k;
    if (nk <= 0) return;
    _mm512_mask_storeu_epi32(d + 64 * k, (__mmask16)(nk >= 16 ? 0xFFFF : (1u << nk) - 1), v);
  };
  part(0, o0);
  part(1, o1);
  part(2, o2);
  part(3, o3);
}

enum { V_GENERIC, V_AVG, V_QUARTER_A, V_QUARTER_B, V_ROW0, V_ROW1 };

// the exact 2 tap shortcuts of the vertical pass (see the AVX2 kernels)
template<int one, bool quarter_ok>
static int vtap_mode(const short* c, int taps)
{
  if (taps == 1 && c[0] == one) return V_ROW0;
  if (taps != 2) return V_GENERIC;
  if (c[0] == one / 2 && c[1] == one / 2) return V_AVG;
  if (quarter_ok && c[0] == one / 4 && c[1] == 3 * one / 4) return V_QUARTER_B;
  if (quarter_ok && c[0] == 3 * one / 4 && c[1] == one / 4) return V_QUARTER_A;
  if (c[0] == one && c[1] == 0) return V_ROW0;
  if (c[0] == 0 && c[1] == one) return V_ROW1;
  return V_GENERIC;
}

// 64 chroma samples of one output row as bytes, natural order (V_ROW0, V_ROW1, V_AVG only)
static AVS_FORCEINLINE __m512i vrow_chroma8_512(const BYTE* const* rows, int mode, int x)
{
  const __m512i a = _mm512_loadu_si512(rows[mode == V_ROW1 ? 1 : 0] + x);
  if (mode == V_AVG)
    return _mm512_avg_epu8(a, _mm512_loadu_si512(rows[1] + x)); // (a + b + 1) >> 1
  return a;
}

// 64 chroma samples as int16 0..255: lo = pixels 16j..16j+7, hi = 16j+8..16j+15 of lane j
static AVS_FORCEINLINE void vrow_chroma16_512(const BYTE* const* rows, const short* coeff, int taps, int mode, int x,
  __m512i& lo, __m512i& hi)
{
  const __m512i zero = _mm512_setzero_si512();
  auto ld = [&](int k) { return _mm512_loadu_si512(rows[k] + x); };
  if (mode == V_ROW0 || mode == V_ROW1 || mode == V_AVG) {
    const __m512i a = vrow_chroma8_512(rows, mode, x);
    lo = _mm512_unpacklo_epi8(a, zero);
    hi = _mm512_unpackhi_epi8(a, zero);
    return;
  }
  if (mode == V_QUARTER_A || mode == V_QUARTER_B) {
    const __m512i a8 = ld(mode == V_QUARTER_A ? 0 : 1), b8 = ld(mode == V_QUARTER_A ? 1 : 0); // a: the 3/4 row
    const __m512i two = _mm512_set1_epi16(2);
    auto q = [&](__m512i a, __m512i b) {
      return _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(a, _mm512_add_epi16(a, a)), _mm512_add_epi16(b, two)), 2);
    };
    lo = q(_mm512_unpacklo_epi8(a8, zero), _mm512_unpacklo_epi8(b8, zero));
    hi = q(_mm512_unpackhi_epi8(a8, zero), _mm512_unpackhi_epi8(b8, zero));
    return;
  }
  const __m512i max8 = _mm512_set1_epi16(255);
  __m512i l0 = zero, l1 = zero, h0 = zero, h1 = zero;
  madd_taps512([&](int k) { return _mm512_unpacklo_epi8(ld(k), zero); }, coeff, taps, l0, l1);
  madd_taps512([&](int k) { return _mm512_unpackhi_epi8(ld(k), zero); }, coeff, taps, h0, h1);
  lo = _mm512_min_epi16(_mm512_max_epi16(_mm512_packs_epi32(finish512<uint8_t, true>(l0), finish512<uint8_t, true>(l1)), zero), max8);
  hi = _mm512_min_epi16(_mm512_max_epi16(_mm512_packs_epi32(finish512<uint8_t, true>(h0), finish512<uint8_t, true>(h1)), zero), max8);
}

// The row kernel with the shared luma term (shared_y_matrix), 64 pixels per step; the AVX2 one lane by lane.
// Register k of the (Y, p) and (U, V) pairs: pixels 16j+4k..16j+4k+3 of lane j.
template<bool hasAlpha, bool uv8>
static void vtaps_sharedy_to_rgb32_avx512(BYTE* dstp, const BYTE* srcY, const BYTE* const* urows, const BYTE* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, int umode, int vmode, const BYTE* srcA, int width,
  const ConversionMatrix& m, const SharedYMatrix& sy, bool stream)
{
  auto pair = [](int lo, int hi) { return _mm512_set1_epi32((int)((uint32_t)(uint16_t)lo | ((uint32_t)(uint16_t)hi << 16))); };
  const __m512i cy = pair(m.y_b, sy.q);
  const __m512i uv_b = pair(m.u_b, m.v_b), uv_g = pair(m.u_g, m.v_g), uv_r = pair(m.u_r, m.v_r);
  const __m512i p8 = _mm512_set1_epi8((char)sy.p);
  const __m512i c128 = _mm512_set1_epi16(128);
  const __m512i zero = _mm512_setzero_si512();

  for (int x = 0; x < width; x += 64) {
    const __m512i y8 = _mm512_loadu_si512(srcY + x);
    const __m512i yp_a = _mm512_unpacklo_epi8(y8, p8), yp_b = _mm512_unpackhi_epi8(y8, p8);
    const __m512i yp[4] = { _mm512_unpacklo_epi8(yp_a, zero), _mm512_unpackhi_epi8(yp_a, zero),
      _mm512_unpacklo_epi8(yp_b, zero), _mm512_unpackhi_epi8(yp_b, zero) };
    __m512i uv[4];
    if constexpr (uv8) {
      const __m512i u8 = vrow_chroma8_512(urows, umode, x), v8 = vrow_chroma8_512(vrows, vmode, x);
      const __m512i a = _mm512_unpacklo_epi8(u8, v8), b = _mm512_unpackhi_epi8(u8, v8);
      uv[0] = _mm512_unpacklo_epi8(a, zero); uv[1] = _mm512_unpackhi_epi8(a, zero);
      uv[2] = _mm512_unpacklo_epi8(b, zero); uv[3] = _mm512_unpackhi_epi8(b, zero);
    }
    else {
      __m512i u_lo, u_hi, v_lo, v_hi;
      vrow_chroma16_512(urows, ucoeff, utaps, umode, x, u_lo, u_hi);
      vrow_chroma16_512(vrows, vcoeff, vtaps, vmode, x, v_lo, v_hi);
      uv[0] = _mm512_unpacklo_epi16(u_lo, v_lo); uv[1] = _mm512_unpackhi_epi16(u_lo, v_lo);
      uv[2] = _mm512_unpacklo_epi16(u_hi, v_hi); uv[3] = _mm512_unpackhi_epi16(u_hi, v_hi);
    }
    __m512i B[4], G[4], R[4];
    for (int k = 0; k < 4; k++) {
      const __m512i c = _mm512_sub_epi16(uv[k], c128);
      const __m512i yt = _mm512_madd_epi16(yp[k], cy);
      B[k] = _mm512_srai_epi32(_mm512_add_epi32(yt, _mm512_madd_epi16(c, uv_b)), 13);
      G[k] = _mm512_srai_epi32(_mm512_add_epi32(yt, _mm512_madd_epi16(c, uv_g)), 13);
      R[k] = _mm512_srai_epi32(_mm512_add_epi32(yt, _mm512_madd_epi16(c, uv_r)), 13);
    }
    const __m512i Bp = _mm512_packus_epi16(_mm512_packs_epi32(B[0], B[1]), _mm512_packs_epi32(B[2], B[3])); // pixels 0-63
    const __m512i Gp = _mm512_packus_epi16(_mm512_packs_epi32(G[0], G[1]), _mm512_packs_epi32(G[2], G[3]));
    const __m512i Rp = _mm512_packus_epi16(_mm512_packs_epi32(R[0], R[1]), _mm512_packs_epi32(R[2], R[3]));
    __m512i A;
    if constexpr (hasAlpha)
      A = _mm512_loadu_si512(srcA + x);
    else
      A = _mm512_set1_epi8(-1);
    const __m512i bg_lo = _mm512_unpacklo_epi8(Bp, Gp), bg_hi = _mm512_unpackhi_epi8(Bp, Gp);
    const __m512i ra_lo = _mm512_unpacklo_epi8(Rp, A), ra_hi = _mm512_unpackhi_epi8(Rp, A);
    const __m512i q0 = _mm512_unpacklo_epi16(bg_lo, ra_lo); // lane j: 16j..16j+3
    const __m512i q1 = _mm512_unpackhi_epi16(bg_lo, ra_lo); // 16j+4..16j+7
    const __m512i q2 = _mm512_unpacklo_epi16(bg_hi, ra_hi); // 16j+8..16j+11
    const __m512i q3 = _mm512_unpackhi_epi16(bg_hi, ra_hi); // 16j+12..16j+15
    // 4x4 transpose of the 128 bit lanes
    const __m512i t0 = _mm512_shuffle_i32x4(q0, q1, 0x44);
    const __m512i t1 = _mm512_shuffle_i32x4(q0, q1, 0xEE);
    const __m512i t2 = _mm512_shuffle_i32x4(q2, q3, 0x44);
    const __m512i t3 = _mm512_shuffle_i32x4(q2, q3, 0xEE);
    const __m512i o0 = _mm512_shuffle_i32x4(t0, t2, 0x88); // pixels 0-15
    const __m512i o1 = _mm512_shuffle_i32x4(t0, t2, 0xDD); // 16-31
    const __m512i o2 = _mm512_shuffle_i32x4(t1, t3, 0x88); // 32-47
    const __m512i o3 = _mm512_shuffle_i32x4(t1, t3, 0xDD); // 48-63
    store_bgra64(dstp + x * 4, o0, o1, o2, o3, width - x, stream);
  }
}

template<bool hasAlpha>
void convert_yuv_vtaps_to_rgb32_avx512(BYTE* dstp, const BYTE* srcY, const BYTE* const* urows, const BYTE* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* srcA, int width, const ConversionMatrix& m, bool stream)
{
  {
    const SharedYMatrix sy = shared_y_matrix(m.y_b, m.y_g, m.y_r, m.offset_y, m.offset_rgb);
    if (sy.ok) {
      constexpr int one = 1 << FPScale8bits;
      const int um = vtap_mode<one, true>(ucoeff, utaps), vm = vtap_mode<one, true>(vcoeff, vtaps);
      auto bytemode = [](int md) { return md == V_ROW0 || md == V_ROW1 || md == V_AVG; };
      if (bytemode(um) && bytemode(vm))
        vtaps_sharedy_to_rgb32_avx512<hasAlpha, true>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, srcA, width, m, sy, stream);
      else
        vtaps_sharedy_to_rgb32_avx512<hasAlpha, false>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, srcA, width, m, sy, stream);
      return;
    }
  }
  auto pair = [](int lo, int hi) { return _mm512_set1_epi32((int)(uint16_t)lo | (hi << 16)); };
  const __m512i yu_b = pair(m.y_b, m.u_b), v1_b = pair(m.v_b, 4096);
  const __m512i yu_g = pair(m.y_g, m.u_g), v1_g = pair(m.v_g, 4096);
  const __m512i yu_r = pair(m.y_r, m.u_r), v1_r = pair(m.v_r, 4096);
  const __m512i offy = _mm512_set1_epi16((short)m.offset_y);
  const __m512i c128 = _mm512_set1_epi16(128);
  const __m512i one16 = _mm512_set1_epi16(1);
  const __m512i offrgb = _mm512_set1_epi16((short)m.offset_rgb);
  const __m512i ff = _mm512_set1_epi16(255);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i two = _mm512_set1_epi16(2);
  constexpr int one = 1 << FPScale8bits;
  const int um = vtap_mode<one, true>(ucoeff, utaps), vm = vtap_mode<one, true>(vcoeff, vtaps);
  auto load8 = [](const BYTE* p) { return _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))); };
  auto chroma = [&](const BYTE* const* rows, const short* coeff, int taps, int mode, int x) {
    switch (mode) {
    case V_ROW0: return load8(rows[0] + x);
    case V_ROW1: return load8(rows[1] + x);
    case V_AVG: return _mm512_avg_epu16(load8(rows[0] + x), load8(rows[1] + x));
    case V_QUARTER_A: { const __m512i a = load8(rows[0] + x);
      return _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(a, _mm512_add_epi16(a, a)), _mm512_add_epi16(load8(rows[1] + x), two)), 2); }
    case V_QUARTER_B: { const __m512i b = load8(rows[1] + x);
      return _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(b, _mm512_add_epi16(b, b)), _mm512_add_epi16(load8(rows[0] + x), two)), 2); }
    default: break;
    }
    __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
    madd_taps512([&](int k) { return load32_epi16<uint8_t, true>(rows[k] + x); }, coeff, taps, lo, hi);
    const __m512i r = _mm512_packs_epi32(finish512<uint8_t, true>(lo), finish512<uint8_t, true>(hi));
    return _mm512_min_epi16(_mm512_max_epi16(r, zero), ff);
  };

  for (int x = 0; x < width; x += 32) {
    const __m512i Y = _mm512_add_epi16(load8(srcY + x), offy);
    const __m512i U = _mm512_sub_epi16(chroma(urows, ucoeff, utaps, um, x), c128);
    const __m512i V = _mm512_sub_epi16(chroma(vrows, vcoeff, vtaps, vm, x), c128);
    const __m512i yu_lo = _mm512_unpacklo_epi16(Y, U), yu_hi = _mm512_unpackhi_epi16(Y, U);
    const __m512i v1_lo = _mm512_unpacklo_epi16(V, one16), v1_hi = _mm512_unpackhi_epi16(V, one16);
    auto channel = [&](__m512i cyu, __m512i cv1) {
      const __m512i lo = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(yu_lo, cyu), _mm512_madd_epi16(v1_lo, cv1)), 13);
      const __m512i hi = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(yu_hi, cyu), _mm512_madd_epi16(v1_hi, cv1)), 13);
      return _mm512_adds_epi16(_mm512_packs_epi32(lo, hi), offrgb); // px 0-31 in order
    };
    const __m512i B = channel(yu_b, v1_b);
    const __m512i G = channel(yu_g, v1_g);
    const __m512i R = channel(yu_r, v1_r);
    __m512i A;
    if constexpr (hasAlpha) A = load8(srcA + x);
    else A = ff;
    store_bgra32(dstp + x * 4, B, G, R, A, width - x, stream);
  }
}

void build_vpair_row_avx512(BYTE* dst, const BYTE* a, const BYTE* b, int width)
{
  const __m512i zero = _mm512_setzero_si512();
  for (int x = 0; x < width; x += 64) {
    const __m512i A = _mm512_loadu_si512(a + x);
    const __m512i B = _mm512_loadu_si512(b + x);
    const __m512i lo = _mm512_unpacklo_epi8(A, B); // lane j: (a, b) of pixels 16j..16j+7
    const __m512i hi = _mm512_unpackhi_epi8(A, B); // 16j+8..16j+15
    __m512i* d = reinterpret_cast<__m512i*>(dst + 4 * x);
    _mm512_store_si512(d + 0, _mm512_unpacklo_epi8(lo, zero)); // 16j..16j+3 as int16 pairs
    _mm512_store_si512(d + 1, _mm512_unpackhi_epi8(lo, zero)); // 16j+4..16j+7
    _mm512_store_si512(d + 2, _mm512_unpacklo_epi8(hi, zero)); // 16j+8..16j+11
    _mm512_store_si512(d + 3, _mm512_unpackhi_epi8(hi, zero)); // 16j+12..16j+15
  }
}

// lo: pixels 16j..16j+7, hi: 16j+8..16j+15 of lane j (int16, 0..255); see vpair_chroma of the AVX2 file
template<int N>
static AVS_FORCEINLINE void vpair_chroma512(const BYTE* const* pairs, const __m512i* c, int n, int x, __m512i& lo, __m512i& hi)
{
  const int cnt = N ? N : n;
  __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
  for (int t = 0; t < cnt; t++) {
    const __m512i* q = reinterpret_cast<const __m512i*>(pairs[t] + 4 * x);
    a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_load_si512(q + 0), c[t]));
    a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_load_si512(q + 1), c[t]));
    a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_load_si512(q + 2), c[t]));
    a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_load_si512(q + 3), c[t]));
  }
  const __m512i rnd = _mm512_set1_epi32(1 << (FPScale8bits - 1));
  a0 = _mm512_srai_epi32(_mm512_add_epi32(a0, rnd), FPScale8bits);
  a1 = _mm512_srai_epi32(_mm512_add_epi32(a1, rnd), FPScale8bits);
  a2 = _mm512_srai_epi32(_mm512_add_epi32(a2, rnd), FPScale8bits);
  a3 = _mm512_srai_epi32(_mm512_add_epi32(a3, rnd), FPScale8bits);
  const __m512i max8 = _mm512_set1_epi16(255);
  lo = _mm512_min_epu16(_mm512_packus_epi32(a0, a1), max8);
  hi = _mm512_min_epu16(_mm512_packus_epi32(a2, a3), max8);
}

template<bool hasAlpha, int N>
static void vpairs_to_rgb32_avx512(BYTE* dstp, const BYTE* srcY, const BYTE* const* upairs, const BYTE* const* vpairs,
  const __m512i* uc, const __m512i* vc, int un, int vn, const BYTE* srcA, int width, const ConversionMatrix& m, bool stream)
{
  auto pair = [](int lo, int hi) { return _mm512_set1_epi32((int)(uint16_t)lo | (hi << 16)); };
  const __m512i yu_b = pair(m.y_b, m.u_b), v1_b = pair(m.v_b, 4096);
  const __m512i yu_g = pair(m.y_g, m.u_g), v1_g = pair(m.v_g, 4096);
  const __m512i yu_r = pair(m.y_r, m.u_r), v1_r = pair(m.v_r, 4096);
  const __m512i offy = _mm512_set1_epi16((short)m.offset_y);
  const __m512i c128 = _mm512_set1_epi16(128);
  const __m512i one16 = _mm512_set1_epi16(1);
  const __m512i offrgb = _mm512_set1_epi16((short)m.offset_rgb);
  const __m512i zero = _mm512_setzero_si512();

  auto matrix32 = [&](__m512i Y, __m512i U, __m512i V, __m512i& B, __m512i& G, __m512i& R) {
    const __m512i yu_lo = _mm512_unpacklo_epi16(Y, U), yu_hi = _mm512_unpackhi_epi16(Y, U);
    const __m512i v1_lo = _mm512_unpacklo_epi16(V, one16), v1_hi = _mm512_unpackhi_epi16(V, one16);
    auto channel = [&](__m512i cyu, __m512i cv1) {
      const __m512i lo = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(yu_lo, cyu), _mm512_madd_epi16(v1_lo, cv1)), 13);
      const __m512i hi = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(yu_hi, cyu), _mm512_madd_epi16(v1_hi, cv1)), 13);
      return _mm512_adds_epi16(_mm512_packs_epi32(lo, hi), offrgb);
    };
    B = channel(yu_b, v1_b);
    G = channel(yu_g, v1_g);
    R = channel(yu_r, v1_r);
  };

  for (int x = 0; x < width; x += 64) {
    __m512i u_lo, u_hi, v_lo, v_hi;
    vpair_chroma512<N>(upairs, uc, un, x, u_lo, u_hi);
    vpair_chroma512<N>(vpairs, vc, vn, x, v_lo, v_hi);
    const __m512i y8 = _mm512_loadu_si512(srcY + x);
    const __m512i y_lo = _mm512_add_epi16(_mm512_unpacklo_epi8(y8, zero), offy); // lane j: 16j..16j+7
    const __m512i y_hi = _mm512_add_epi16(_mm512_unpackhi_epi8(y8, zero), offy); // 16j+8..16j+15
    __m512i B_lo, G_lo, R_lo, B_hi, G_hi, R_hi;
    matrix32(y_lo, _mm512_sub_epi16(u_lo, c128), _mm512_sub_epi16(v_lo, c128), B_lo, G_lo, R_lo);
    matrix32(y_hi, _mm512_sub_epi16(u_hi, c128), _mm512_sub_epi16(v_hi, c128), B_hi, G_hi, R_hi);
    const __m512i B = _mm512_packus_epi16(B_lo, B_hi); // pixels 0-63 in order
    const __m512i G = _mm512_packus_epi16(G_lo, G_hi);
    const __m512i R = _mm512_packus_epi16(R_lo, R_hi);
    __m512i A;
    if constexpr (hasAlpha)
      A = _mm512_loadu_si512(srcA + x);
    else
      A = _mm512_set1_epi8(-1);
    const __m512i bg_lo = _mm512_unpacklo_epi8(B, G), bg_hi = _mm512_unpackhi_epi8(B, G);
    const __m512i ra_lo = _mm512_unpacklo_epi8(R, A), ra_hi = _mm512_unpackhi_epi8(R, A);
    const __m512i q0 = _mm512_unpacklo_epi16(bg_lo, ra_lo); // lane j: 16j..16j+3
    const __m512i q1 = _mm512_unpackhi_epi16(bg_lo, ra_lo); // 16j+4..16j+7
    const __m512i q2 = _mm512_unpacklo_epi16(bg_hi, ra_hi); // 16j+8..16j+11
    const __m512i q3 = _mm512_unpackhi_epi16(bg_hi, ra_hi); // 16j+12..16j+15
    // 4x4 transpose of the 128 bit lanes
    const __m512i t0 = _mm512_shuffle_i32x4(q0, q1, 0x44); // q0.0 q0.1 q1.0 q1.1
    const __m512i t1 = _mm512_shuffle_i32x4(q0, q1, 0xEE); // q0.2 q0.3 q1.2 q1.3
    const __m512i t2 = _mm512_shuffle_i32x4(q2, q3, 0x44);
    const __m512i t3 = _mm512_shuffle_i32x4(q2, q3, 0xEE);
    const __m512i o0 = _mm512_shuffle_i32x4(t0, t2, 0x88); // q0.0 q1.0 q2.0 q3.0: pixels 0-15
    const __m512i o1 = _mm512_shuffle_i32x4(t0, t2, 0xDD); // 16-31
    const __m512i o2 = _mm512_shuffle_i32x4(t1, t3, 0x88); // 32-47
    const __m512i o3 = _mm512_shuffle_i32x4(t1, t3, 0xDD); // 48-63
    store_bgra64(dstp + x * 4, o0, o1, o2, o3, width - x, stream);
  }
}

template<bool hasAlpha>
void convert_yuv_vpairs_to_rgb32_avx512(BYTE* dstp, const BYTE* srcY, const BYTE* const* upairs, const BYTE* const* vpairs,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* srcA, int width, const ConversionMatrix& m, bool stream)
{
  __m512i uc[8], vc[8];
  const int un = (utaps + 1) / 2, vn = (vtaps + 1) / 2;
  for (int t = 0; t < un; t++)
    uc[t] = _mm512_set1_epi32((int)(uint16_t)ucoeff[2 * t] | ((2 * t + 1 < utaps ? (int)ucoeff[2 * t + 1] : 0) << 16));
  for (int t = 0; t < vn; t++)
    vc[t] = _mm512_set1_epi32((int)(uint16_t)vcoeff[2 * t] | ((2 * t + 1 < vtaps ? (int)vcoeff[2 * t + 1] : 0) << 16));
  if (un == 2 && vn == 2)
    vpairs_to_rgb32_avx512<hasAlpha, 2>(dstp, srcY, upairs, vpairs, uc, vc, 2, 2, srcA, width, m, stream);
  else if (un == 3 && vn == 3)
    vpairs_to_rgb32_avx512<hasAlpha, 3>(dstp, srcY, upairs, vpairs, uc, vc, 3, 3, srcA, width, m, stream);
  else
    vpairs_to_rgb32_avx512<hasAlpha, 0>(dstp, srcY, upairs, vpairs, uc, vc, un, vn, srcA, width, m, stream);
}

template void convert_yuv_vpairs_to_rgb32_avx512<false>(BYTE*, const BYTE*, const BYTE* const*, const BYTE* const*, const short*, const short*, int, int, const BYTE*, int, const ConversionMatrix&, bool);
template void convert_yuv_vpairs_to_rgb32_avx512<true>(BYTE*, const BYTE*, const BYTE* const*, const BYTE* const*, const short*, const short*, int, int, const BYTE*, int, const ConversionMatrix&, bool);

template<bool lessthan16bit, bool hasAlpha, int NPG>
static void yuv16_vtaps_rgb32_avx512_impl(BYTE* dstp, const uint16_t* srcY, const uint16_t* const* urows, const uint16_t* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* a8, int width, const FusedFloatMatrix& fm, int bits, bool stream)
{
  constexpr int one = 1 << FPScale16bits;
  const int limit = (1 << bits) - 1;
  const __m512i vlimit16 = _mm512_set1_epi16((short)limit);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i half = _mm512_set1_epi16((short)(1 << (bits - 1)));
  const __m512i offset_in = _mm512_set1_epi32(fm.offset_in);
  const __m512 cy_g = _mm512_set1_ps(fm.y_g), cu_g = _mm512_set1_ps(fm.u_g), cv_g = _mm512_set1_ps(fm.v_g);
  const __m512 cy_b = _mm512_set1_ps(fm.y_b), cu_b = _mm512_set1_ps(fm.u_b), cv_b = _mm512_set1_ps(fm.v_b);
  const __m512 cy_r = _mm512_set1_ps(fm.y_r), cu_r = _mm512_set1_ps(fm.u_r), cv_r = _mm512_set1_ps(fm.v_r);
  const __m512 off = _mm512_set1_ps(fm.offset_out);
  const __m512 rounder = _mm512_set1_ps(0.5f);
  const __m512i ff = _mm512_set1_epi16(255);
  const __m512i two = _mm512_set1_epi16(2);
  const int um = vtap_mode<one, lessthan16bit>(ucoeff, utaps), vm = vtap_mode<one, lessthan16bit>(vcoeff, vtaps);
  auto ld = [](const uint16_t* p) { return _mm512_loadu_si512(p); };
  // generic taps: the row pointers and the coefficient pairs once per row, not in every step (MSVC reloaded the
  // pointers and rebuilt each pair per step). An odd last tap: coefficient 0 with a copy of the last row, adds 0.
  const uint16_t* ur[17];
  const uint16_t* vr[17];
  __m512i ucp[8], vcp[8];
  auto prep = [](const uint16_t* const* rows, const short* c, int taps, const uint16_t** r, __m512i* cp) {
    for (int k = 0; k < taps; k++) r[k] = rows[k];
    r[taps] = rows[taps - 1];
    for (int t = 0; 2 * t < taps; t++)
      cp[t] = _mm512_set1_epi32((int)((uint32_t)(uint16_t)c[2 * t] | ((uint32_t)(uint16_t)(2 * t + 1 < taps ? c[2 * t + 1] : 0) << 16)));
    return (taps + 1) / 2;
  };
  const int unp = prep(urows, ucoeff, utaps, ur, ucp), vnp = prep(vrows, vcoeff, vtaps, vr, vcp);
  // NPG > 0: both planes take the generic taps with NPG pairs (4:2:0 bicubic: 2, spline36: 3): the pairs written
  // out with constant indexes, no mode test and no tap loop in the pixel loop (MSVC kept both per step)
  auto chroma_fixed = [&](const uint16_t* const* rows, const __m512i* cp, int x) {
    __m512i lo = zero, hi = zero;
    auto pair = [&](const uint16_t* ra, const uint16_t* rb, __m512i c) {
      const __m512i a = load32_epi16<uint16_t, lessthan16bit>(ra + x);
      const __m512i b = load32_epi16<uint16_t, lessthan16bit>(rb + x);
      lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a, b), c));
      hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a, b), c));
    };
    pair(rows[0], rows[1], cp[0]);
    pair(rows[2], rows[3], cp[1]);
    if constexpr (NPG == 3) pair(rows[4], rows[5], cp[2]);
    const __m512i r = _mm512_packus_epi32(finish512<uint16_t, lessthan16bit>(lo), finish512<uint16_t, lessthan16bit>(hi));
    return lessthan16bit ? _mm512_min_epu16(r, vlimit16) : r;
  };
  auto chroma = [&](const uint16_t* const* rows, const __m512i* cp, int np, int mode, int x) {
    switch (mode) {
    case V_ROW0: return ld(rows[0] + x);
    case V_ROW1: return ld(rows[1] + x);
    case V_AVG: return _mm512_avg_epu16(ld(rows[0] + x), ld(rows[1] + x));
    case V_QUARTER_A: { const __m512i a = ld(rows[0] + x);
      return _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(a, _mm512_add_epi16(a, a)), _mm512_add_epi16(ld(rows[1] + x), two)), 2); }
    case V_QUARTER_B: { const __m512i b = ld(rows[1] + x);
      return _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(b, _mm512_add_epi16(b, b)), _mm512_add_epi16(ld(rows[0] + x), two)), 2); }
    default: break;
    }
    __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
    for (int t = 0; t < np; t++) {
      const __m512i a = load32_epi16<uint16_t, lessthan16bit>(rows[2 * t] + x);
      const __m512i b = load32_epi16<uint16_t, lessthan16bit>(rows[2 * t + 1] + x);
      lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a, b), cp[t]));
      hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a, b), cp[t]));
    }
    const __m512i r = _mm512_packus_epi32(finish512<uint16_t, lessthan16bit>(lo), finish512<uint16_t, lessthan16bit>(hi));
    return lessthan16bit ? _mm512_min_epu16(r, vlimit16) : r;
  };
  auto to_float_chroma = [&](__m512i c, __m512& f_lo, __m512& f_hi) {
    c = _mm512_sub_epi16(c, half);
    const __m512i sign = _mm512_srai_epi16(c, 15);
    f_lo = _mm512_cvtepi32_ps(_mm512_unpacklo_epi16(c, sign));
    f_hi = _mm512_cvtepi32_ps(_mm512_unpackhi_epi16(c, sign));
  };

  for (int x = 0; x < width; x += 32) {
    const __m512i Y = ld(srcY + x);
    const __m512 y_lo = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_unpacklo_epi16(Y, zero), offset_in));
    const __m512 y_hi = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_unpackhi_epi16(Y, zero), offset_in));
    __m512 u_lo, u_hi, v_lo, v_hi;
    if constexpr (NPG > 0) {
      to_float_chroma(chroma_fixed(ur, ucp, x), u_lo, u_hi);
      to_float_chroma(chroma_fixed(vr, vcp, x), v_lo, v_hi);
    }
    else {
      to_float_chroma(chroma(ur, ucp, unp, um, x), u_lo, u_hi);
      to_float_chroma(chroma(vr, vcp, vnp, vm, x), v_lo, v_hi);
    }
    auto channel = [&](__m512 cy, __m512 cu, __m512 cv) {
      const __m512 o_lo = _mm512_fmadd_ps(cv, v_lo, _mm512_fmadd_ps(cu, u_lo, _mm512_fmadd_ps(cy, y_lo, off)));
      const __m512 o_hi = _mm512_fmadd_ps(cv, v_hi, _mm512_fmadd_ps(cu, u_hi, _mm512_fmadd_ps(cy, y_hi, off)));
      const __m512i i_lo = _mm512_cvttps_epi32(_mm512_add_ps(o_lo, rounder));
      const __m512i i_hi = _mm512_cvttps_epi32(_mm512_add_ps(o_hi, rounder));
      return _mm512_packus_epi32(i_lo, i_hi); // px 0-31 in order, uint16
    };
    const __m512i G = channel(cy_g, cu_g, cv_g);
    const __m512i B = channel(cy_b, cu_b, cv_b);
    const __m512i R = channel(cy_r, cu_r, cv_r);
    __m512i A;
    if constexpr (hasAlpha) A = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a8 + x)));
    else A = ff;
    store_bgra32(dstp + x * 4, B, G, R, A, width - x, stream);
  }
}

template<bool lessthan16bit, bool hasAlpha>
void convert_yuv16_vtaps_to_rgb32_avx512(BYTE* dstp, const uint16_t* srcY, const uint16_t* const* urows, const uint16_t* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* a8, int width, const FusedFloatMatrix& fm, int bits, bool stream)
{
  const bool generic = utaps >= 3 && vtaps >= 3; // 3 or more taps: always the generic path (shortcuts are for 1-2 taps)
  const int np = (utaps + 1) / 2;
  if (generic && np == (vtaps + 1) / 2 && (np == 2 || np == 3)) {
    if (np == 2) yuv16_vtaps_rgb32_avx512_impl<lessthan16bit, hasAlpha, 2>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, a8, width, fm, bits, stream);
    else yuv16_vtaps_rgb32_avx512_impl<lessthan16bit, hasAlpha, 3>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, a8, width, fm, bits, stream);
    return;
  }
  yuv16_vtaps_rgb32_avx512_impl<lessthan16bit, hasAlpha, 0>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, a8, width, fm, bits, stream);
}

// see h_up2_pairs_avx2: tap pairs from overlapping loads; 64 (8 bit) or 32 (16 bit) i per step
template<typename pixel_t, bool lessthan16bit, int T, int D>
static int h_up2_pairs_avx512(pixel_t* dst, const pixel_t* src, int i_begin, int i_end,
  int o_even, int o_odd, const short* c_even, const short* c_odd, int limit)
{
  constexpr int NP = T / 2;
  constexpr int step = sizeof(pixel_t) == 1 ? 64 : 32;
  __m512i ce[NP], co[NP];
  for (int t = 0; t < NP; t++) {
    ce[t] = _mm512_set1_epi32((int)(uint16_t)c_even[2 * t] | ((int)c_even[2 * t + 1] << 16));
    co[t] = _mm512_set1_epi32((int)(uint16_t)c_odd[2 * t] | ((int)c_odd[2 * t + 1] << 16));
  }
  const int end = i_begin + (i_end - i_begin) / step * step;
  const __m512i zero = _mm512_setzero_si512();
  const __m512i perm0 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
  const __m512i perm1 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
  for (int i = i_begin; i < end; i += step) {
    const pixel_t* se = src + i + o_even;
    const pixel_t* so = src + i + o_odd;
    if constexpr (sizeof(pixel_t) == 1) {
      // per tap pair t, no arrays of loaded samples (MSVC kept such arrays on the stack when it did not unroll):
      // from se + k (k = 2t, 2t + 1) the int16 view gives the pairs of the even outputs 2d (k = 2t) and 2d + 1 (k = 2t + 1);
      // the odd phase reads from se + D (D >= 0) or its own so (D < 0)
      __m512i eel = zero, eeh = zero, eol = zero, eoh = zero, oel = zero, oeh = zero, ool = zero, ooh = zero;
      for (int t = 0; t < NP; t++) {
        const __m512i a8 = _mm512_loadu_si512(se + 2 * t), b8 = _mm512_loadu_si512(se + 2 * t + 1);
        const __m512i al = _mm512_unpacklo_epi8(a8, zero);
        const __m512i ah = _mm512_unpackhi_epi8(a8, zero);
        const __m512i bl = _mm512_unpacklo_epi8(b8, zero);
        const __m512i bh = _mm512_unpackhi_epi8(b8, zero);
        eel = _mm512_add_epi32(eel, _mm512_madd_epi16(al, ce[t]));
        eeh = _mm512_add_epi32(eeh, _mm512_madd_epi16(ah, ce[t]));
        eol = _mm512_add_epi32(eol, _mm512_madd_epi16(bl, ce[t]));
        eoh = _mm512_add_epi32(eoh, _mm512_madd_epi16(bh, ce[t]));
        if constexpr (D == 0) {
          oel = _mm512_add_epi32(oel, _mm512_madd_epi16(al, co[t]));
          oeh = _mm512_add_epi32(oeh, _mm512_madd_epi16(ah, co[t]));
          ool = _mm512_add_epi32(ool, _mm512_madd_epi16(bl, co[t]));
          ooh = _mm512_add_epi32(ooh, _mm512_madd_epi16(bh, co[t]));
        }
        else if constexpr (D == 1) {
          const __m512i c8 = _mm512_loadu_si512(se + 2 * t + 2);
          oel = _mm512_add_epi32(oel, _mm512_madd_epi16(bl, co[t]));
          oeh = _mm512_add_epi32(oeh, _mm512_madd_epi16(bh, co[t]));
          ool = _mm512_add_epi32(ool, _mm512_madd_epi16(_mm512_unpacklo_epi8(c8, zero), co[t]));
          ooh = _mm512_add_epi32(ooh, _mm512_madd_epi16(_mm512_unpackhi_epi8(c8, zero), co[t]));
        }
        else {
          const __m512i p8 = _mm512_loadu_si512(so + 2 * t), q8 = _mm512_loadu_si512(so + 2 * t + 1);
          oel = _mm512_add_epi32(oel, _mm512_madd_epi16(_mm512_unpacklo_epi8(p8, zero), co[t]));
          oeh = _mm512_add_epi32(oeh, _mm512_madd_epi16(_mm512_unpackhi_epi8(p8, zero), co[t]));
          ool = _mm512_add_epi32(ool, _mm512_madd_epi16(_mm512_unpacklo_epi8(q8, zero), co[t]));
          ooh = _mm512_add_epi32(ooh, _mm512_madd_epi16(_mm512_unpackhi_epi8(q8, zero), co[t]));
        }
      }
      auto fin = [](__m512i v) { return finish512<uint8_t, true>(v); };
      const __m512i bl = _mm512_packus_epi16(_mm512_packs_epi32(fin(eel), fin(eol)), _mm512_packs_epi32(fin(oel), fin(ool)));
      const __m512i bh = _mm512_packus_epi16(_mm512_packs_epi32(fin(eeh), fin(eoh)), _mm512_packs_epi32(fin(oeh), fin(ooh)));
      const __m512i idx = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 8, 4, 12, 1, 9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15));
      const __m512i rl = _mm512_shuffle_epi8(bl, idx); // lane j: output bytes 32j..32j+15
      const __m512i rh = _mm512_shuffle_epi8(bh, idx); // 32j+16..32j+31
      _mm512_storeu_si512(dst + 2 * i, _mm512_permutex2var_epi64(rl, perm0, rh));
      _mm512_storeu_si512(dst + 2 * i + 64, _mm512_permutex2var_epi64(rl, perm1, rh));
    }
    else {
      // per tap pair t, no arrays of loaded samples (see the 8 bit branch)
      __m512i ee = zero, eo = zero, oe = zero, oo = zero;
      for (int t = 0; t < NP; t++) {
        const __m512i a = load32_epi16<pixel_t, lessthan16bit>(se + 2 * t);
        const __m512i b = load32_epi16<pixel_t, lessthan16bit>(se + 2 * t + 1);
        ee = _mm512_add_epi32(ee, _mm512_madd_epi16(a, ce[t]));
        eo = _mm512_add_epi32(eo, _mm512_madd_epi16(b, ce[t]));
        if constexpr (D == 0) {
          oe = _mm512_add_epi32(oe, _mm512_madd_epi16(a, co[t]));
          oo = _mm512_add_epi32(oo, _mm512_madd_epi16(b, co[t]));
        }
        else if constexpr (D == 1) {
          oe = _mm512_add_epi32(oe, _mm512_madd_epi16(b, co[t]));
          oo = _mm512_add_epi32(oo, _mm512_madd_epi16(load32_epi16<pixel_t, lessthan16bit>(se + 2 * t + 2), co[t]));
        }
        else {
          oe = _mm512_add_epi32(oe, _mm512_madd_epi16(load32_epi16<pixel_t, lessthan16bit>(so + 2 * t), co[t]));
          oo = _mm512_add_epi32(oo, _mm512_madd_epi16(load32_epi16<pixel_t, lessthan16bit>(so + 2 * t + 1), co[t]));
        }
      }
      auto fin = [](__m512i v) { return finish512<pixel_t, lessthan16bit>(v); };
      __m512i a = _mm512_packus_epi32(fin(ee), fin(eo));
      __m512i b = _mm512_packus_epi32(fin(oe), fin(oo));
      if constexpr (lessthan16bit) {
        const __m512i vlimit = _mm512_set1_epi16((short)limit);
        a = _mm512_min_epu16(a, vlimit);
        b = _mm512_min_epu16(b, vlimit);
      }
      const __m512i e = _mm512_unpacklo_epi16(a, b);
      const __m512i o = _mm512_unpackhi_epi16(a, b);
      const __m512i w0 = _mm512_unpacklo_epi32(e, o); // lane j: m 4j, 4j+1
      const __m512i w1 = _mm512_unpackhi_epi32(e, o); // m 4j+2, 4j+3
      _mm512_storeu_si512(dst + 2 * i, _mm512_permutex2var_epi64(w0, perm0, w1));
      _mm512_storeu_si512(dst + 2 * i + 32, _mm512_permutex2var_epi64(w0, perm1, w1));
    }
  }
  return end;
}

template<typename pixel_t, bool lessthan16bit>
void fused_resize_h_up2_avx512(pixel_t* dst, const pixel_t* src, int i_begin, int i_end,
  int o_even, int o_odd, const short* c_even, const short* c_odd, int taps, int limit)
{
  constexpr int one = 1 << (sizeof(pixel_t) == 1 ? FPScale8bits : FPScale16bits);
  // e, o: 64 bytes in i order -> interleaved e0 o0 e1 o1 ... (128 bytes)
  const __m512i interleave_idx = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7);
  auto store_pair = [&](int i, __m512i e, __m512i o) {
    e = _mm512_permutexvar_epi64(interleave_idx, e);
    o = _mm512_permutexvar_epi64(interleave_idx, o);
    if constexpr (sizeof(pixel_t) == 1) {
      _mm512_storeu_si512(dst + 2 * i, _mm512_unpacklo_epi8(e, o));
      _mm512_storeu_si512(dst + 2 * i + 64, _mm512_unpackhi_epi8(e, o));
    }
    else {
      _mm512_storeu_si512(dst + 2 * i, _mm512_unpacklo_epi16(e, o));
      _mm512_storeu_si512(dst + 2 * i + 32, _mm512_unpackhi_epi16(e, o));
    }
  };
  constexpr int step = sizeof(pixel_t) == 1 ? 64 : 32;
  auto ld = [](const pixel_t* p) { return _mm512_loadu_si512(p); };
  const bool dup = taps == 1 && c_even[0] == one && c_odd[0] == one;
  const bool left_bilinear = taps == 2 && c_even[0] == one && c_even[1] == 0 && c_odd[0] == one / 2 && c_odd[1] == one / 2;
  const bool center_bilinear = taps == 2 && (sizeof(pixel_t) == 1 || lessthan16bit) &&
    c_even[0] == one / 4 && c_even[1] == 3 * one / 4 && c_odd[0] == 3 * one / 4 && c_odd[1] == one / 4 && o_odd == o_even + 1;
  int i = i_begin;
  if (dup || left_bilinear || center_bilinear) {
    const int i_fast_end = i_begin + (i_end - i_begin) / step * step;
    for (; i < i_fast_end; i += step) {
      __m512i e, o;
      if (dup) {
        e = ld(src + i + o_even);
        o = ld(src + i + o_odd);
      }
      else if (left_bilinear) {
        e = ld(src + i + o_even);
        if constexpr (sizeof(pixel_t) == 1) o = _mm512_avg_epu8(ld(src + i + o_odd), ld(src + i + o_odd + 1));
        else o = _mm512_avg_epu16(ld(src + i + o_odd), ld(src + i + o_odd + 1));
      }
      else {
        const pixel_t* q = src + i + o_even;
        const __m512i two = _mm512_set1_epi16(2);
        if constexpr (sizeof(pixel_t) == 1) {
          auto quarter = [&](int half) { // 32 samples from half * 32, as 16 bit
            const __m512i a = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32 * half)));
            const __m512i b = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 1 + 32 * half)));
            const __m512i c = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 2 + 32 * half)));
            const __m512i b3 = _mm512_add_epi16(_mm512_add_epi16(b, _mm512_add_epi16(b, b)), two);
            return std::make_pair(_mm512_srli_epi16(_mm512_add_epi16(b3, a), 2), _mm512_srli_epi16(_mm512_add_epi16(b3, c), 2));
          };
          const auto lo = quarter(0), hi = quarter(1);
          // 16 bit, i 0-31 and 32-63 -> bytes in i order
          e = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi16_epi8(lo.first)), _mm512_cvtepi16_epi8(hi.first), 1);
          o = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi16_epi8(lo.second)), _mm512_cvtepi16_epi8(hi.second), 1);
        }
        else {
          const __m512i a = ld(q), b = ld(q + 1), c = ld(q + 2);
          const __m512i b3 = _mm512_add_epi16(_mm512_add_epi16(b, _mm512_add_epi16(b, b)), two);
          e = _mm512_srli_epi16(_mm512_add_epi16(b3, a), 2);
          o = _mm512_srli_epi16(_mm512_add_epi16(b3, c), 2);
        }
      }
      store_pair(i, e, o);
    }
  }
  else {
    if (taps == 4)
      i = o_odd == o_even ? h_up2_pairs_avx512<pixel_t, lessthan16bit, 4, 0>(dst, src, i, i_end, o_even, o_odd, c_even, c_odd, limit)
        : o_odd == o_even + 1 ? h_up2_pairs_avx512<pixel_t, lessthan16bit, 4, 1>(dst, src, i, i_end, o_even, o_odd, c_even, c_odd, limit)
        : h_up2_pairs_avx512<pixel_t, lessthan16bit, 4, -1>(dst, src, i, i_end, o_even, o_odd, c_even, c_odd, limit);
    else if (taps == 6)
      i = o_odd == o_even ? h_up2_pairs_avx512<pixel_t, lessthan16bit, 6, 0>(dst, src, i, i_end, o_even, o_odd, c_even, c_odd, limit)
        : o_odd == o_even + 1 ? h_up2_pairs_avx512<pixel_t, lessthan16bit, 6, 1>(dst, src, i, i_end, o_even, o_odd, c_even, c_odd, limit)
        : h_up2_pairs_avx512<pixel_t, lessthan16bit, 6, -1>(dst, src, i, i_end, o_even, o_odd, c_even, c_odd, limit);
    const __m512i vlimit = _mm512_set1_epi32(limit);
    const __m512i zero = _mm512_setzero_si512();
    const int i_gen_end = i + (i_end - i) / 32 * 32;
    for (; i < i_gen_end; i += 32) {
      __m512i elo = _mm512_setzero_si512(), ehi = _mm512_setzero_si512();
      __m512i olo = _mm512_setzero_si512(), ohi = _mm512_setzero_si512();
      const pixel_t* se = src + i + o_even;
      const pixel_t* so = src + i + o_odd;
      madd_taps512([&](int k) { return load32_epi16<pixel_t, lessthan16bit>(se + k); }, c_even, taps, elo, ehi);
      madd_taps512([&](int k) { return load32_epi16<pixel_t, lessthan16bit>(so + k); }, c_odd, taps, olo, ohi);
      elo = finish512<pixel_t, lessthan16bit>(elo); ehi = finish512<pixel_t, lessthan16bit>(ehi);
      olo = finish512<pixel_t, lessthan16bit>(olo); ohi = finish512<pixel_t, lessthan16bit>(ohi);
      if constexpr (sizeof(pixel_t) == 1) {
        __m512i e = _mm512_packs_epi32(elo, ehi); // i 0-31 in order, int16
        __m512i o = _mm512_packs_epi32(olo, ohi);
        const __m512i max8 = _mm512_set1_epi16(255);
        e = _mm512_min_epi16(_mm512_max_epi16(e, zero), max8);
        o = _mm512_min_epi16(_mm512_max_epi16(o, zero), max8);
        _mm512_storeu_si512(dst + 2 * i, _mm512_or_si512(e, _mm512_slli_epi16(o, 8)));
      }
      else {
        elo = _mm512_min_epi32(_mm512_max_epi32(elo, zero), vlimit);
        ehi = _mm512_min_epi32(_mm512_max_epi32(ehi, zero), vlimit);
        olo = _mm512_min_epi32(_mm512_max_epi32(olo, zero), vlimit);
        ohi = _mm512_min_epi32(_mm512_max_epi32(ohi, zero), vlimit);
        const __m512i rlo = _mm512_or_si512(elo, _mm512_slli_epi32(olo, 16)); // lane j: i 8j..8j+3
        const __m512i rhi = _mm512_or_si512(ehi, _mm512_slli_epi32(ohi, 16)); // lane j: i 8j+4..8j+7
        _mm512_storeu_si512(dst + 2 * i, _mm512_permutex2var_epi64(rlo, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), rhi));
        _mm512_storeu_si512(dst + 2 * i + 32, _mm512_permutex2var_epi64(rlo, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), rhi));
      }
    }
  }
  if (i < i_end) // a multiple of 16
    fused_resize_h_up2_avx2<pixel_t, lessthan16bit>(dst, src, i, i_end, o_even, o_odd, c_even, c_odd, taps, limit);
}

template void convert_yuv_vtaps_to_rgb32_avx512<false>(BYTE*, const BYTE*, const BYTE* const*, const BYTE* const*, const short*, const short*, int, int, const BYTE*, int, const ConversionMatrix&, bool);
template void convert_yuv_vtaps_to_rgb32_avx512<true>(BYTE*, const BYTE*, const BYTE* const*, const BYTE* const*, const short*, const short*, int, int, const BYTE*, int, const ConversionMatrix&, bool);
#define INST16(LT, A) template void convert_yuv16_vtaps_to_rgb32_avx512<LT, A>(BYTE*, const uint16_t*, const uint16_t* const*, const uint16_t* const*, \
  const short*, const short*, int, int, const BYTE*, int, const FusedFloatMatrix&, int, bool);
INST16(true, false) INST16(true, true) INST16(false, false) INST16(false, true)
#undef INST16
template void fused_resize_h_up2_avx512<uint8_t, true>(uint8_t*, const uint8_t*, int, int, int, int, const short*, const short*, int, int);
template void fused_resize_h_up2_avx512<uint8_t, false>(uint8_t*, const uint8_t*, int, int, int, int, const short*, const short*, int, int);
template void fused_resize_h_up2_avx512<uint16_t, true>(uint16_t*, const uint16_t*, int, int, int, int, const short*, const short*, int, int);
template void fused_resize_h_up2_avx512<uint16_t, false>(uint16_t*, const uint16_t*, int, int, int, int, const short*, const short*, int, int);
