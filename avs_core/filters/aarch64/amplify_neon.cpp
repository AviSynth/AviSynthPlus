// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// Amplify / AmplifydB / Normalize sample scaling (AArch64 NEON)
//
// The same formula as the C path in core/audio.cpp (round_saturate), lane by lane:
//   p = sample * factor (double); p = min(max(p, lo - 0.5), hi); y = p + (0.5 - lo); result = floor(y) + lo
// y is never negative, so the truncating conversion (fcvtzu) is the floor; "+ lo" is then a flip of the sign bit
// of the 16 / 32 bit pattern.
// The max/min between the multiply and the add keeps them apart: GCC implements vmulq_f64 / vaddq_f64 as plain
// vector operators and would contract a multiply feeding an add into FMLA; here it cannot, the rounding is the
// same as on the C and the x86 paths.
// 16 samples per step with multi-register loads / stores and eight independent double chains: 4-10% faster
// than one chain at a time on a Cortex-A76. Doubles have two lanes only: 16 bit audio stays about 2x slower
// than the old 17 bit fixed point C code there (exact now), 32 bit and float are a bit faster.
//
// ISA file rule: only intrinsics and static helpers here, no std:: code and no external-linkage inline
// function.

#include "amplify_neon.h"
#include <arm_neon.h>

// p * f, clamped to [lo - 0.5, hi], + (0.5 - lo): y >= 0
#define CLAMP_ADD(p, f) vaddq_f64(vminq_f64(vmaxq_f64(vmulq_f64(p, f), vlo), vhi), voff)

size_t scale_samples_int16_neon(int16_t* samples, size_t n, const double* factors, size_t period)
{
  const float64x2_t vlo = vdupq_n_f64(-32768.5), vhi = vdupq_n_f64(32767.0), voff = vdupq_n_f64(32768.5);
  const uint16x8_t flip = vdupq_n_u16(0x8000);
  const size_t nv = n & ~(size_t)15;
  size_t k = 0;
  for (size_t i = 0; i < nv; i += 16) {
    const int16x8x2_t x = vld1q_s16_x2(samples + i);
    const float64x2x4_t fa = vld1q_f64_x4(factors + k);
    const float64x2x4_t fb = vld1q_f64_x4(factors + k + 8);
    // 16 bit -> f32 (exact) -> f64
    const float32x4_t x0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(x.val[0])));
    const float32x4_t x1 = vcvtq_f32_s32(vmovl_high_s16(x.val[0]));
    const float32x4_t x2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(x.val[1])));
    const float32x4_t x3 = vcvtq_f32_s32(vmovl_high_s16(x.val[1]));
    const float64x2_t y0 = CLAMP_ADD(vcvt_f64_f32(vget_low_f32(x0)), fa.val[0]);
    const float64x2_t y1 = CLAMP_ADD(vcvt_high_f64_f32(x0), fa.val[1]);
    const float64x2_t y2 = CLAMP_ADD(vcvt_f64_f32(vget_low_f32(x1)), fa.val[2]);
    const float64x2_t y3 = CLAMP_ADD(vcvt_high_f64_f32(x1), fa.val[3]);
    const float64x2_t y4 = CLAMP_ADD(vcvt_f64_f32(vget_low_f32(x2)), fb.val[0]);
    const float64x2_t y5 = CLAMP_ADD(vcvt_high_f64_f32(x2), fb.val[1]);
    const float64x2_t y6 = CLAMP_ADD(vcvt_f64_f32(vget_low_f32(x3)), fb.val[2]);
    const float64x2_t y7 = CLAMP_ADD(vcvt_high_f64_f32(x3), fb.val[3]);
    // floor (y >= 0), 0..65535; + lo as a sign flip of the 16 bit pattern
    const uint32x4_t u0 = vcombine_u32(vmovn_u64(vcvtq_u64_f64(y0)), vmovn_u64(vcvtq_u64_f64(y1)));
    const uint32x4_t u1 = vcombine_u32(vmovn_u64(vcvtq_u64_f64(y2)), vmovn_u64(vcvtq_u64_f64(y3)));
    const uint32x4_t u2 = vcombine_u32(vmovn_u64(vcvtq_u64_f64(y4)), vmovn_u64(vcvtq_u64_f64(y5)));
    const uint32x4_t u3 = vcombine_u32(vmovn_u64(vcvtq_u64_f64(y6)), vmovn_u64(vcvtq_u64_f64(y7)));
    int16x8x2_t r;
    r.val[0] = vreinterpretq_s16_u16(veorq_u16(vcombine_u16(vmovn_u32(u0), vmovn_u32(u1)), flip));
    r.val[1] = vreinterpretq_s16_u16(veorq_u16(vcombine_u16(vmovn_u32(u2), vmovn_u32(u3)), flip));
    vst1q_s16_x2(samples + i, r);
    k += 16;
    if (k == period) k = 0;
  }
  return nv;
}

size_t scale_samples_int32_neon(int32_t* samples, size_t n, const double* factors, size_t period)
{
  const float64x2_t vlo = vdupq_n_f64(-2147483648.5), vhi = vdupq_n_f64(2147483647.0), voff = vdupq_n_f64(2147483648.5);
  const uint32x4_t flip = vdupq_n_u32(0x80000000u);
  const size_t nv = n & ~(size_t)15;
  size_t k = 0;
  for (size_t i = 0; i < nv; i += 16) {
    const int32x4x4_t x = vld1q_s32_x4(samples + i);
    const float64x2x4_t fa = vld1q_f64_x4(factors + k);
    const float64x2x4_t fb = vld1q_f64_x4(factors + k + 8);
    float64x2_t y[8];
    for (int j = 0; j < 4; j++) {
      y[2 * j] = vcvtq_f64_s64(vmovl_s32(vget_low_s32(x.val[j])));
      y[2 * j + 1] = vcvtq_f64_s64(vmovl_high_s32(x.val[j]));
    }
    y[0] = CLAMP_ADD(y[0], fa.val[0]); y[1] = CLAMP_ADD(y[1], fa.val[1]);
    y[2] = CLAMP_ADD(y[2], fa.val[2]); y[3] = CLAMP_ADD(y[3], fa.val[3]);
    y[4] = CLAMP_ADD(y[4], fb.val[0]); y[5] = CLAMP_ADD(y[5], fb.val[1]);
    y[6] = CLAMP_ADD(y[6], fb.val[2]); y[7] = CLAMP_ADD(y[7], fb.val[3]);
    int32x4x4_t r;
    for (int j = 0; j < 4; j++) // floor (y >= 0), 0..2^32-1; + lo as a sign flip of the 32 bit pattern
      r.val[j] = vreinterpretq_s32_u32(veorq_u32(vcombine_u32(vmovn_u64(vcvtq_u64_f64(y[2 * j])), vmovn_u64(vcvtq_u64_f64(y[2 * j + 1]))), flip));
    vst1q_s32_x4(samples + i, r);
    k += 16;
    if (k == period) k = 0;
  }
  return nv;
}

// float: multiplied in double, rounded to float once; no saturation (only a conversion saturates)
size_t scale_samples_float_neon(float* samples, size_t n, const double* factors, size_t period)
{
  const size_t nv = n & ~(size_t)15;
  size_t k = 0;
  for (size_t i = 0; i < nv; i += 16) {
    const float32x4x4_t x = vld1q_f32_x4(samples + i);
    const float64x2x4_t fa = vld1q_f64_x4(factors + k);
    const float64x2x4_t fb = vld1q_f64_x4(factors + k + 8);
    float32x4x4_t r;
    r.val[0] = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(x.val[0])), fa.val[0])), vmulq_f64(vcvt_high_f64_f32(x.val[0]), fa.val[1]));
    r.val[1] = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(x.val[1])), fa.val[2])), vmulq_f64(vcvt_high_f64_f32(x.val[1]), fa.val[3]));
    r.val[2] = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(x.val[2])), fb.val[0])), vmulq_f64(vcvt_high_f64_f32(x.val[2]), fb.val[1]));
    r.val[3] = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(x.val[3])), fb.val[2])), vmulq_f64(vcvt_high_f64_f32(x.val[3]), fb.val[3]));
    vst1q_f32_x4(samples + i, r);
    k += 16;
    if (k == period) k = 0;
  }
  return nv;
}
