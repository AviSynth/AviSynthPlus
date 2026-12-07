// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// 16 bit float rows with AArch64 NEON fcvtl / fcvtn (base ARMv8-A, no FP16 arithmetic extension).
// fcvtn rounds by FPCR.RMode: round to nearest even is the default (Linux, Windows, macOS).
// Conditions for bit-identity with core/float16.h: FPCR.RMode = nearest (default), FPCR.DN = 0 (default:
// NaN payloads are kept, as on x86 F16C), FPCR.AHP = 0 (IEEE half, not the ARM alternative format).
// FPCR.FZ only flushes float subnormal inputs, which round to a half zero anyway.
// Checked: bit-identical to core/float16.h for all 65536 halfs and all 2^32 floats under qemu-aarch64 and on a
// Raspberry Pi 5 (Cortex-A76), default FPCR (helper/float16/neon_exact.cpp, 2026-12-06).
// One 8-sample step per iteration on purpose: 2x8 and 4x8 unrolled loops measured the same on the Pi 5
// (helper/float16/neon_bench.cpp, GCC 14 -O2): about 4.8 Gsamples/s both ways on an L1-resident row (load/store
// bound), 1.6 (half -> float) and 2.0 (float -> half) Gsamples/s on a 4K plane (memory bound). C: 0.3-0.5.
// Padded rows: 8 samples per step, no scalar tail; see the condition in convert_float16.h.

#include <avs/config.h>
#include "../convert_float16.h"
#include <arm_neon.h>

void convert_half_to_float_row_neon(const uint16_t* src, float* dst, int n)
{
  for (int x = 0; x < n; x += 8) {
    const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + x));
    vst1q_f32(dst + x, vcvt_f32_f16(vget_low_f16(h)));
    vst1q_f32(dst + x + 4, vcvt_high_f32_f16(h));
  }
}

void convert_float_to_half_row_neon(const float* src, uint16_t* dst, int n)
{
  for (int x = 0; x < n; x += 8) {
    const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + x));
    const float16x8_t h = vcvt_high_f16_f32(lo, vld1q_f32(src + x + 4));
    vst1q_u16(dst + x, vreinterpretq_u16_f16(h));
  }
}
