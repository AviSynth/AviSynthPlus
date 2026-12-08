// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// 16 bit float (half) rows <-> 32 bit float rows. All paths give the same bits as the scalar reference in
// core/float16.h: half -> float exact; float -> half round to nearest even, overflow to infinity, NaN quiet.
// n is the number of samples.
// The SIMD versions (and so get_float16_row_functions) work on padded rows, as most converters do: they read
// and write up to n rounded up to 16 samples, i.e. up to 32 bytes of half and 64 bytes of float past the row end.
// The C versions read and write exactly n samples (reference, and the fallback without F16C/NEON).
// Windowed work that must keep exact dimensions (a part of a row, as in Layer, Overlay or masks) needs exact-width
// SIMD versions (with a tail step); none exists yet, add them when such a caller comes.
// All of these are memory bound on a frame (see the measurements in aarch64/convert_float16_neon.cpp). Allowed for frame rows (pitch aligned to 64 bytes; reading up to 64 bytes past the
// last pixel of a frame is allowed, also for cropped frames; writes only to frames of our own), and for buffers
// with a 64 byte aligned pitch.

#ifndef __Convert_Float16_H__
#define __Convert_Float16_H__

#include <avisynth.h>
#include <avs/alignment.h>
#include <cstdint>

typedef void (*HalfToFloatRowFn)(const uint16_t* src, float* dst, int n);
typedef void (*FloatToHalfRowFn)(const float* src, uint16_t* dst, int n);

void convert_half_to_float_row_c(const uint16_t* src, float* dst, int n);
void convert_float_to_half_row_c(const float* src, uint16_t* dst, int n);

#ifdef INTEL_INTRINSICS
// AVX2 file, uses F16C (vcvtph2ps, vcvtps2ph): dispatch on CPUF_AVX2 and CPUF_F16C
void convert_half_to_float_row_avx2(const uint16_t* src, float* dst, int n);
void convert_float_to_half_row_avx2(const float* src, uint16_t* dst, int n);
#ifdef INTEL_INTRINSICS_AVX512
// AVX-512F (zmm vcvtph2ps, vcvtps2ph): dispatch on CPUF_AVX512_BASE. INTEL_INTRINSICS_AVX512: x64 builds with
// a compiler that supports the AVX-512 features (CMake DEFINE_AVX512); the *_avx512b.cpp file is built only then.
void convert_half_to_float_row_avx512(const uint16_t* src, float* dst, int n);
void convert_float_to_half_row_avx512(const float* src, uint16_t* dst, int n);
#endif // INTEL_INTRINSICS_AVX512
#endif // INTEL_INTRINSICS

#ifdef NEON_INTRINSICS
void convert_half_to_float_row_neon(const uint16_t* src, float* dst, int n);
void convert_float_to_half_row_neon(const float* src, uint16_t* dst, int n);
#endif

// the fastest available pair for the CPU flags
void get_float16_row_functions(int64_t cpuflags, HalfToFloatRowFn& to_float, FloatToHalfRowFn& to_half);

// Fused range change of whole planes, one pass: (x - src_offset) * mul_factor + dst_offset with FMA, between
// 16 bit float and 32 bit float (h2h: half -> half, h2f: half -> float, f2h: float -> half). x is widened
// exactly; the result rounded once (to half for a half target). The same bits as the row buffer path with the
// AVX2/AVX-512 float range function (convert_float_to_float_avx2/avx512). width in samples. Padded rows as above.
typedef void (*Float16RangeFn)(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset);
#ifdef INTEL_INTRINSICS
void convert_range_h2h_avx2(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset);
void convert_range_h2f_avx2(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset);
void convert_range_f2h_avx2(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset);
#ifdef INTEL_INTRINSICS_AVX512
void convert_range_h2h_avx512(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset);
void convert_range_h2f_avx512(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset);
void convert_range_f2h_avx512(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset);
#endif // INTEL_INTRINSICS_AVX512
#endif // INTEL_INTRINSICS
// nullptr when there is no fused version for the CPU (C: the row buffer path is used)
void get_float16_range_functions(int64_t cpuflags, Float16RangeFn& h2h, Float16RangeFn& h2f, Float16RangeFn& f2h);

// 16 bit float filters (Mask, ColorKeyMask, Subtract, Dissolve): rows widened to 32 bit float by the row converters
// above, the 32 bit float code on them, the result rounded once: the float32 wrap's result without its frame copies.
// Rows: padded for the SIMD converters (64 bytes past the row).
struct HalfRows {
  HalfToFloatRowFn to_float;
  FloatToHalfRowFn to_half;
  IScriptEnvironment* env;
  float* buf;
  size_t stride; // floats
  HalfRows(IScriptEnvironment* _env, int width, int rows) : env(_env) {
    get_float16_row_functions(env->GetCPUFlags(), to_float, to_half);
    stride = AlignNumber((size_t)width, (size_t)16) + 16;
    buf = static_cast<float*>(env->Allocate(stride * rows * sizeof(float), 64, AVS_POOLED_ALLOC));
    if (!buf)
      env->ThrowError("Could not reserve memory.");
  }
  ~HalfRows() { env->Free(buf); }
  float* row(int i) { return buf + stride * i; }
  float* widen(int i, const BYTE* src, int width) { to_float(reinterpret_cast<const uint16_t*>(src), row(i), width); return row(i); }
  void store(int i, BYTE* dst, int width) { to_half(row(i), reinterpret_cast<uint16_t*>(dst), width); }
};

#endif // __Convert_Float16_H__
