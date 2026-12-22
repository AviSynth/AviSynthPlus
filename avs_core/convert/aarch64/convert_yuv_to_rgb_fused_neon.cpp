// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// NEON kernels of the fused YUV -> RGB32 converter (convert_yuv_to_rgb_fused.cpp). Same integer arithmetic as the
// resizer's C reference and convert_yv24_to_rgb_c; above 8 bits the float workflow of convert_yuv_to_planarrgb_c with
// the fused multiply-adds GCC/Clang make of it (-ffp-contract=fast), so the output equals the generic chain.

#include <avs/config.h>
#include "convert_yuv_to_rgb_fused_neon.h"
#include "../intel/convert_yuv_to_rgb_fused_avx2.h" // FusedFloatMatrix (plain struct, no intrinsics)
#include "../../filters/resample_functions.h"
#include "../convert_matrix.h"
#include <arm_neon.h>
#include <cstdint>

namespace {

// int32 sums -> rounded >> fp_bits -> 0..65535 (16 bit: the pivot added back)
template<int fp_bits, bool pivot>
AVS_FORCEINLINE uint16x8_t finish_u16(int32x4_t lo, int32x4_t hi)
{
  int32x4_t a = vrshrq_n_s32(lo, fp_bits); // (x + (1 << (fp_bits - 1))) >> fp_bits
  int32x4_t b = vrshrq_n_s32(hi, fp_bits);
  if constexpr (pivot) {
    const int32x4_t p = vdupq_n_s32(32768);
    a = vaddq_s32(a, p);
    b = vaddq_s32(b, p);
  }
  return vcombine_u16(vqmovun_s32(a), vqmovun_s32(b));
}

// 16 bit samples as int16 (16 bit: minus 32768, the pivot of the C reference)
template<bool lessthan16bit>
AVS_FORCEINLINE int16x8_t s16_of(uint16x8_t v)
{
  if constexpr (!lessthan16bit)
    v = veorq_u16(v, vdupq_n_u16(0x8000));
  return vreinterpretq_s16_u16(v);
}

// the exact shortcuts of the 1 and 2 tap vertical arithmetic (see the AVX2 kernels)
enum { V_GENERIC, V_AVG, V_QUARTER_A, V_QUARTER_B, V_ROW0, V_ROW1 };
int vtap_mode(const short* c, int taps, int one, bool quarter_ok)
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

// 16 chroma samples of one output row, 8 bit
AVS_FORCEINLINE uint8x16_t chroma8(const BYTE* const* rows, const short* coeff, int taps, int mode, int x)
{
  switch (mode) {
  case V_ROW0: return vld1q_u8(rows[0] + x);
  case V_ROW1: return vld1q_u8(rows[1] + x);
  case V_AVG: return vrhaddq_u8(vld1q_u8(rows[0] + x), vld1q_u8(rows[1] + x)); // (a + b + 1) >> 1
  case V_QUARTER_A:
  case V_QUARTER_B: {
    const uint8x16_t a = vld1q_u8(rows[mode == V_QUARTER_A ? 0 : 1] + x); // the 3/4 row
    const uint8x16_t b = vld1q_u8(rows[mode == V_QUARTER_A ? 1 : 0] + x);
    const uint8x8_t three = vdup_n_u8(3);
    const uint16x8_t lo = vaddw_u8(vmull_u8(vget_low_u8(a), three), vget_low_u8(b));
    const uint16x8_t hi = vaddw_high_u8(vmull_high_u8(a, vdupq_n_u8(3)), b);
    return vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2)); // (3a + b + 2) >> 2
  }
  default: break;
  }
  int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
  for (int k = 0; k < taps; k++) {
    const uint8x16_t v = vld1q_u8(rows[k] + x);
    const int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v)));
    const int16x8_t hi = vreinterpretq_s16_u16(vmovl_high_u8(v));
    const int16_t c = coeff[k];
    a0 = vmlal_n_s16(a0, vget_low_s16(lo), c);
    a1 = vmlal_high_n_s16(a1, lo, c);
    a2 = vmlal_n_s16(a2, vget_low_s16(hi), c);
    a3 = vmlal_high_n_s16(a3, hi, c);
  }
  // clamped to 0..255 as the 8 bit intermediate
  return vcombine_u8(vqmovn_u16(finish_u16<FPScale8bits, false>(a0, a1)), vqmovn_u16(finish_u16<FPScale8bits, false>(a2, a3)));
}

// 8 chroma samples of one output row, 10-16 bit
template<bool lessthan16bit>
AVS_FORCEINLINE uint16x8_t chroma16(const uint16_t* const* rows, const short* coeff, int taps, int mode, int x, uint16x8_t vlimit)
{
  switch (mode) {
  case V_ROW0: return vld1q_u16(rows[0] + x);
  case V_ROW1: return vld1q_u16(rows[1] + x);
  case V_AVG: return vrhaddq_u16(vld1q_u16(rows[0] + x), vld1q_u16(rows[1] + x));
  case V_QUARTER_A:
  case V_QUARTER_B: { // lessthan16bit only (vtap_mode): 3a + b + 2 < 65536
    const uint16x8_t a = vld1q_u16(rows[mode == V_QUARTER_A ? 0 : 1] + x);
    const uint16x8_t b = vld1q_u16(rows[mode == V_QUARTER_A ? 1 : 0] + x);
    return vrshrq_n_u16(vmlaq_n_u16(b, a, 3), 2);
  }
  default: break;
  }
  int32x4_t lo = vdupq_n_s32(0), hi = lo;
  for (int k = 0; k < taps; k++) {
    const int16x8_t v = s16_of<lessthan16bit>(vld1q_u16(rows[k] + x));
    const int16_t c = coeff[k];
    lo = vmlal_n_s16(lo, vget_low_s16(v), c);
    hi = vmlal_high_n_s16(hi, v, c);
  }
  const uint16x8_t r = finish_u16<FPScale16bits, !lessthan16bit>(lo, hi);
  return lessthan16bit ? vminq_u16(r, vlimit) : r;
}

// Fixed generic taps (NT, 4:2:0 bicubic: 4, spline36: 6): the tap loop written out, the coefficients as lanes of c
// and the row pointers in registers, all set up once per row (the runtime loop reloaded both in every step).
template<int K, int NT>
AVS_FORCEINLINE void tap8(int32x4_t& a0, int32x4_t& a1, int32x4_t& a2, int32x4_t& a3, const BYTE* const* r, int16x8_t c, int x)
{
  if constexpr (K < NT) {
    const uint8x16_t v = vld1q_u8(r[K] + x);
    const int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v)));
    const int16x8_t hi = vreinterpretq_s16_u16(vmovl_high_u8(v));
    a0 = vmlal_laneq_s16(a0, vget_low_s16(lo), c, K);
    a1 = vmlal_high_laneq_s16(a1, lo, c, K);
    a2 = vmlal_laneq_s16(a2, vget_low_s16(hi), c, K);
    a3 = vmlal_high_laneq_s16(a3, hi, c, K);
    tap8<K + 1, NT>(a0, a1, a2, a3, r, c, x);
  }
}

template<int NT>
AVS_FORCEINLINE uint8x16_t chroma8_fixed(const BYTE* const* r, int16x8_t c, int x)
{
  int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
  tap8<0, NT>(a0, a1, a2, a3, r, c, x);
  return vcombine_u8(vqmovn_u16(finish_u16<FPScale8bits, false>(a0, a1)), vqmovn_u16(finish_u16<FPScale8bits, false>(a2, a3)));
}

template<int K, int NT, bool lessthan16bit>
AVS_FORCEINLINE void tap16(int32x4_t& lo, int32x4_t& hi, const uint16_t* const* r, int16x8_t c, int x)
{
  if constexpr (K < NT) {
    const int16x8_t v = s16_of<lessthan16bit>(vld1q_u16(r[K] + x));
    lo = vmlal_laneq_s16(lo, vget_low_s16(v), c, K);
    hi = vmlal_high_laneq_s16(hi, v, c, K);
    tap16<K + 1, NT, lessthan16bit>(lo, hi, r, c, x);
  }
}

template<int NT, bool lessthan16bit>
AVS_FORCEINLINE uint16x8_t chroma16_fixed(const uint16_t* const* r, int16x8_t c, int x, uint16x8_t vlimit)
{
  int32x4_t lo = vdupq_n_s32(0), hi = lo;
  tap16<0, NT, lessthan16bit>(lo, hi, r, c, x);
  const uint16x8_t res = finish_u16<FPScale16bits, !lessthan16bit>(lo, hi);
  return lessthan16bit ? vminq_u16(res, vlimit) : res;
}

// the coefficients of one row as an int16x8_t (taps <= 8; a copy, the program row may end right after them)
AVS_FORCEINLINE int16x8_t coeff_vec(const short* c, int taps)
{
  int16_t t[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  for (int k = 0; k < taps && k < 8; k++) t[k] = c[k];
  return vld1q_s16(t);
}

// fixed tap count for both planes: NT (4 or 6) when both take the generic path with that many taps, else 0
int fixed_taps(int um, int vm, int utaps, int vtaps)
{
  if (um != V_GENERIC || vm != V_GENERIC || utaps != vtaps) return 0;
  return (utaps == 4 || utaps == 6) ? utaps : 0;
}

} // namespace

template<typename pixel_t, bool lessthan16bit>
void fused_resize_h_up2_neon(pixel_t* dst, const pixel_t* src, int i_begin, int i_end,
  int o_even, int o_odd, const short* c_even, const short* c_odd, int taps, int limit)
{
  if constexpr (sizeof(pixel_t) == 1) {
    AVS_UNUSED(limit); // 255: the saturating narrow
    for (int i = i_begin; i < i_end; i += 16) {
      const uint8_t* se = src + i + o_even;
      const uint8_t* so = src + i + o_odd;
      int32x4_t e0 = vdupq_n_s32(0), e1 = e0, e2 = e0, e3 = e0, o0 = e0, o1 = e0, o2 = e0, o3 = e0;
      for (int k = 0; k < taps; k++) {
        const uint8x16_t ve = vld1q_u8(se + k);
        const uint8x16_t vo = vld1q_u8(so + k);
        const int16x8_t el = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ve))), eh = vreinterpretq_s16_u16(vmovl_high_u8(ve));
        const int16x8_t ol = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vo))), oh = vreinterpretq_s16_u16(vmovl_high_u8(vo));
        const int16_t ce = c_even[k], co = c_odd[k];
        e0 = vmlal_n_s16(e0, vget_low_s16(el), ce);
        e1 = vmlal_high_n_s16(e1, el, ce);
        e2 = vmlal_n_s16(e2, vget_low_s16(eh), ce);
        e3 = vmlal_high_n_s16(e3, eh, ce);
        o0 = vmlal_n_s16(o0, vget_low_s16(ol), co);
        o1 = vmlal_high_n_s16(o1, ol, co);
        o2 = vmlal_n_s16(o2, vget_low_s16(oh), co);
        o3 = vmlal_high_n_s16(o3, oh, co);
      }
      uint8x16x2_t eo;
      eo.val[0] = vcombine_u8(vqmovn_u16(finish_u16<FPScale8bits, false>(e0, e1)), vqmovn_u16(finish_u16<FPScale8bits, false>(e2, e3)));
      eo.val[1] = vcombine_u8(vqmovn_u16(finish_u16<FPScale8bits, false>(o0, o1)), vqmovn_u16(finish_u16<FPScale8bits, false>(o2, o3)));
      vst2q_u8(dst + 2 * i, eo); // e0 o0 e1 o1 ...
    }
  }
  else {
    const uint16x8_t vlimit = vdupq_n_u16((uint16_t)limit);
    for (int i = i_begin; i < i_end; i += 8) {
      const uint16_t* se = src + i + o_even;
      const uint16_t* so = src + i + o_odd;
      int32x4_t e0 = vdupq_n_s32(0), e1 = e0, o0 = e0, o1 = e0;
      for (int k = 0; k < taps; k++) {
        const int16x8_t ve = s16_of<lessthan16bit>(vld1q_u16(se + k));
        const int16x8_t vo = s16_of<lessthan16bit>(vld1q_u16(so + k));
        e0 = vmlal_n_s16(e0, vget_low_s16(ve), c_even[k]);
        e1 = vmlal_high_n_s16(e1, ve, c_even[k]);
        o0 = vmlal_n_s16(o0, vget_low_s16(vo), c_odd[k]);
        o1 = vmlal_high_n_s16(o1, vo, c_odd[k]);
      }
      uint16x8x2_t eo;
      eo.val[0] = finish_u16<FPScale16bits, !lessthan16bit>(e0, e1);
      eo.val[1] = finish_u16<FPScale16bits, !lessthan16bit>(o0, o1);
      if constexpr (lessthan16bit) {
        eo.val[0] = vminq_u16(eo.val[0], vlimit);
        eo.val[1] = vminq_u16(eo.val[1], vlimit);
      }
      vst2q_u16(dst + 2 * i, eo);
    }
  }
}

namespace {
// one channel of 8 pixels: (k + cy * Y + cu * U + cv * V) >> 13 (floor, as the C), then the 0..255 clamp by saturating
// narrows; the coefficients are lanes of k8 (and of k4 for the 9th)
template<int LY, int LU, int LV, bool V_IN_K4>
AVS_FORCEINLINE uint8x8_t channel8(int16x8_t Y, int16x8_t U, int16x8_t V, int16x8_t k8, int16x4_t k4, int32x4_t k)
{
  int32x4_t lo = vmlal_laneq_s16(k, vget_low_s16(Y), k8, LY);
  int32x4_t hi = vmlal_high_laneq_s16(k, Y, k8, LY);
  lo = vmlal_laneq_s16(lo, vget_low_s16(U), k8, LU);
  hi = vmlal_high_laneq_s16(hi, U, k8, LU);
  if constexpr (V_IN_K4) {
    lo = vmlal_lane_s16(lo, vget_low_s16(V), k4, LV);
    hi = vmlal_high_lane_s16(hi, V, k4, LV);
  }
  else {
    lo = vmlal_laneq_s16(lo, vget_low_s16(V), k8, LV);
    hi = vmlal_high_laneq_s16(hi, V, k8, LV);
  }
  return vqmovn_u16(vcombine_u16(vqmovun_s32(vshrq_n_s32(lo, 13)), vqmovun_s32(vshrq_n_s32(hi, 13))));
}
} // namespace

namespace {
// VT: -1: both chroma rows used as they are (4:4:4, point or 1:1 vertical); 4, 6: fixed generic taps (chroma8_fixed);
// 0: the mode of each plane tested per step (chroma8). VT != 0: no mode test in the loop.
template<bool hasAlpha, int VT>
void vtaps_to_rgb32_neon(BYTE* dstp, const BYTE* srcY, const BYTE* const* urows, const BYTE* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, int um, int vm, const BYTE* srcA, int width,
  const ConversionMatrix& m)
{
  // c = ((y * (Y + offset_y) + u * (U - 128) + v * (V - 128) + 4096 + (offset_rgb << 13)) >> 13), clamped, as
  // convert_yv24_to_rgb_c; the constant part y * offset_y - 128 * (u + v) + 4096 + (offset_rgb << 13) per channel
  // (int32, the same sum), so U and V go into the multiply-adds as they are (as convert_yv24_to_rgb_neon)
  auto k = [&](int cy, int cu, int cv) { return vdupq_n_s32(cy * m.offset_y - 128 * (cu + cv) + 4096 + m.offset_rgb * 8192); };
  const int32x4_t k_b = k(m.y_b, m.u_b, m.v_b), k_g = k(m.y_g, m.u_g, m.v_g), k_r = k(m.y_r, m.u_r, m.v_r);
  // the 9 coefficients in two vectors for lane-indexed multiply-adds (as convert_yv24_to_rgb_neon): with 9 scalar
  // operands GCC ran out of registers and reloaded one from the stack in every step
  const int16_t kc[8] = { (int16_t)m.y_b, (int16_t)m.u_b, (int16_t)m.v_b, (int16_t)m.y_g, (int16_t)m.u_g, (int16_t)m.v_g,
    (int16_t)m.y_r, (int16_t)m.u_r };
  const int16x8_t k8 = vld1q_s16(kc);
  const int16x4_t k4 = vdup_n_s16((int16_t)m.v_r);
  const BYTE* u0 = urows[0];
  const BYTE* v0 = vrows[0];
  const BYTE* ur[8] = {};
  const BYTE* vr[8] = {};
  int16x8_t uc = vdupq_n_s16(0), vc = uc;
  if constexpr (VT > 0) {
    for (int k = 0; k < VT; k++) { ur[k] = urows[k]; vr[k] = vrows[k]; }
    uc = coeff_vec(ucoeff, utaps);
    vc = coeff_vec(vcoeff, vtaps);
  }

  for (int x = 0; x < width; x += 16) {
    const uint8x16_t y8 = vld1q_u8(srcY + x);
    uint8x16_t u8, v8;
    if constexpr (VT < 0) {
      u8 = vld1q_u8(u0 + x);
      v8 = vld1q_u8(v0 + x);
    }
    else if constexpr (VT > 0) {
      u8 = chroma8_fixed<VT>(ur, uc, x);
      v8 = chroma8_fixed<VT>(vr, vc, x);
    }
    else {
      u8 = chroma8(urows, ucoeff, utaps, um, x);
      v8 = chroma8(vrows, vcoeff, vtaps, vm, x);
    }
    const int16x8_t yl = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y8))), yh = vreinterpretq_s16_u16(vmovl_high_u8(y8));
    const int16x8_t ul = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(u8))), uh = vreinterpretq_s16_u16(vmovl_high_u8(u8));
    const int16x8_t vl = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v8))), vh = vreinterpretq_s16_u16(vmovl_high_u8(v8));
    uint8x16x4_t bgra;
    bgra.val[0] = vcombine_u8(channel8<0, 1, 2, false>(yl, ul, vl, k8, k4, k_b), channel8<0, 1, 2, false>(yh, uh, vh, k8, k4, k_b));
    bgra.val[1] = vcombine_u8(channel8<3, 4, 5, false>(yl, ul, vl, k8, k4, k_g), channel8<3, 4, 5, false>(yh, uh, vh, k8, k4, k_g));
    bgra.val[2] = vcombine_u8(channel8<6, 7, 0, true>(yl, ul, vl, k8, k4, k_r), channel8<6, 7, 0, true>(yh, uh, vh, k8, k4, k_r));
    if constexpr (hasAlpha) bgra.val[3] = vld1q_u8(srcA + x);
    else bgra.val[3] = vdupq_n_u8(255);
    vst4q_u8(dstp + 4 * x, bgra);
  }
}
} // namespace

template<bool hasAlpha>
void convert_yuv_vtaps_to_rgb32_neon(BYTE* dstp, const BYTE* srcY, const BYTE* const* urows, const BYTE* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* srcA, int width, const ConversionMatrix& m)
{
  constexpr int one = 1 << FPScale8bits;
  const int um = vtap_mode(ucoeff, utaps, one, true), vm = vtap_mode(vcoeff, vtaps, one, true);
  const int nt = fixed_taps(um, vm, utaps, vtaps);
  if (um == V_ROW0 && vm == V_ROW0)
    vtaps_to_rgb32_neon<hasAlpha, -1>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, srcA, width, m);
  else if (nt == 4)
    vtaps_to_rgb32_neon<hasAlpha, 4>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, srcA, width, m);
  else if (nt == 6)
    vtaps_to_rgb32_neon<hasAlpha, 6>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, srcA, width, m);
  else
    vtaps_to_rgb32_neon<hasAlpha, 0>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, srcA, width, m);
}

namespace {
// NT: 4, 6: fixed generic taps for both planes (chroma16_fixed); 0: the mode of each plane per step (chroma16)
template<bool lessthan16bit, bool hasAlpha, int NT>
void yuv16_vtaps_to_rgb32_neon(BYTE* dstp, const uint16_t* srcY, const uint16_t* const* urows, const uint16_t* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, int um, int vm, const BYTE* a8, int width,
  const FusedFloatMatrix& fm, int bits)
{
  const uint16_t* ur[8] = {};
  const uint16_t* vr[8] = {};
  int16x8_t uc = vdupq_n_s16(0), vc = uc;
  if constexpr (NT > 0) {
    for (int k = 0; k < NT; k++) { ur[k] = urows[k]; vr[k] = vrows[k]; }
    uc = coeff_vec(ucoeff, utaps);
    vc = coeff_vec(vcoeff, vtaps);
  }
  const uint16x8_t vlimit = vdupq_n_u16((uint16_t)((1 << bits) - 1));
  const int32x4_t offset_in = vdupq_n_s32(fm.offset_in);
  const int32x4_t half = vdupq_n_s32(1 << (bits - 1));
  const float32x4_t off = vdupq_n_f32(fm.offset_out);
  const float32x4_t rounder = vdupq_n_f32(0.5f);

  for (int x = 0; x < width; x += 8) {
    const uint16x8_t Y = vld1q_u16(srcY + x);
    uint16x8_t U, V;
    if constexpr (NT > 0) {
      U = chroma16_fixed<NT, lessthan16bit>(ur, uc, x, vlimit);
      V = chroma16_fixed<NT, lessthan16bit>(vr, vc, x, vlimit);
    }
    else {
      U = chroma16<lessthan16bit>(urows, ucoeff, utaps, um, x, vlimit);
      V = chroma16<lessthan16bit>(vrows, vcoeff, vtaps, vm, x, vlimit);
    }
    // (float)(Y + offset_in), (float)(U - half): exact int -> float, as the C
    const float32x4_t y0 = vcvtq_f32_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(Y))), offset_in));
    const float32x4_t y1 = vcvtq_f32_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_high_u16(Y)), offset_in));
    const float32x4_t u0 = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(U))), half));
    const float32x4_t u1 = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_high_u16(U)), half));
    const float32x4_t v0 = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(V))), half));
    const float32x4_t v1 = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_high_u16(V)), half));
    auto channel = [&](float cy, float cu, float cv) {
      // ((k0 * Y + off) + k1 * U) + k2 * V as fused multiply-adds, then (int)(x + 0.5f) and the 0..255 clamp
      const float32x4_t o0 = vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(off, y0, cy), u0, cu), v0, cv);
      const float32x4_t o1 = vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(off, y1, cy), u1, cu), v1, cv);
      const int32x4_t i0 = vcvtq_s32_f32(vaddq_f32(o0, rounder)); // truncation toward zero
      const int32x4_t i1 = vcvtq_s32_f32(vaddq_f32(o1, rounder));
      return vqmovn_u16(vcombine_u16(vqmovun_s32(i0), vqmovun_s32(i1)));
    };
    uint8x8x4_t bgra;
    bgra.val[0] = channel(fm.y_b, fm.u_b, fm.v_b);
    bgra.val[1] = channel(fm.y_g, fm.u_g, fm.v_g);
    bgra.val[2] = channel(fm.y_r, fm.u_r, fm.v_r);
    if constexpr (hasAlpha) bgra.val[3] = vld1_u8(a8 + x);
    else bgra.val[3] = vdup_n_u8(255);
    vst4_u8(dstp + 4 * x, bgra);
  }
}
} // namespace

template<bool lessthan16bit, bool hasAlpha>
void convert_yuv16_vtaps_to_rgb32_neon(BYTE* dstp, const uint16_t* srcY, const uint16_t* const* urows, const uint16_t* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* a8, int width, const FusedFloatMatrix& fm, int bits)
{
  constexpr int one = 1 << FPScale16bits;
  const int um = vtap_mode(ucoeff, utaps, one, lessthan16bit), vm = vtap_mode(vcoeff, vtaps, one, lessthan16bit);
  const int nt = fixed_taps(um, vm, utaps, vtaps);
  if (nt == 4)
    yuv16_vtaps_to_rgb32_neon<lessthan16bit, hasAlpha, 4>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, a8, width, fm, bits);
  else if (nt == 6)
    yuv16_vtaps_to_rgb32_neon<lessthan16bit, hasAlpha, 6>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, a8, width, fm, bits);
  else
    yuv16_vtaps_to_rgb32_neon<lessthan16bit, hasAlpha, 0>(dstp, srcY, urows, vrows, ucoeff, vcoeff, utaps, vtaps, um, vm, a8, width, fm, bits);
}

template void fused_resize_h_up2_neon<uint8_t, true>(uint8_t*, const uint8_t*, int, int, int, int, const short*, const short*, int, int);
template void fused_resize_h_up2_neon<uint8_t, false>(uint8_t*, const uint8_t*, int, int, int, int, const short*, const short*, int, int);
template void fused_resize_h_up2_neon<uint16_t, true>(uint16_t*, const uint16_t*, int, int, int, int, const short*, const short*, int, int);
template void fused_resize_h_up2_neon<uint16_t, false>(uint16_t*, const uint16_t*, int, int, int, int, const short*, const short*, int, int);
template void convert_yuv_vtaps_to_rgb32_neon<false>(BYTE*, const BYTE*, const BYTE* const*, const BYTE* const*, const short*, const short*, int, int, const BYTE*, int, const ConversionMatrix&);
template void convert_yuv_vtaps_to_rgb32_neon<true>(BYTE*, const BYTE*, const BYTE* const*, const BYTE* const*, const short*, const short*, int, int, const BYTE*, int, const ConversionMatrix&);
#define INST16(LT, A) template void convert_yuv16_vtaps_to_rgb32_neon<LT, A>(BYTE*, const uint16_t*, const uint16_t* const*, \
  const uint16_t* const*, const short*, const short*, int, int, const BYTE*, int, const FusedFloatMatrix&, int);
INST16(true, false) INST16(true, true) INST16(false, false) INST16(false, true)
#undef INST16
