// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// Fused planar YUV(A) 8-16 bit -> packed RGB24/RGB32, see the header.
//
// Optimizing assumptions (the output stays bit-identical to the old ConvertToPlanarGeneric +
// ConvertYUV444ToRGB chain):
// - Chroma upsampling uses the resizer's own ResamplingProgram (offsets, coefficients, edge handling).
//   No filter constant is hard-coded: chroma placement and resizer parameters (b/c, taps) come with it.
// - Horizontal: a 2x upscale has period 2 in the program (one coefficient set for every even and one
//   for every odd output pixel, the source offset advancing by one pixel per pair). AnalyzeUp2 checks
//   this from the middle pair outward, with exact coefficient and offset matches. Only that inner range
//   uses the SIMD kernels, the two coefficient sets held in registers. The edges, where the resizer
//   shortens or renormalizes the kernel, run the generic per-pixel C loop with the program's own values.
//   For 2x the pattern held in every test (all placements, odd widths, up to 16 taps).
//   No 2x pattern (4:1:1 and 4:1:0 are 4x; more than 16 taps; width < 64): the whole row goes through
//   the horizontal resizer's own SIMD kernel (FilteredResizeH::GetResampler, one row per call, on a
//   copy of the program), the same arithmetic as the C row. Before it was the C row: 4:1:1 2160p
//   bicubic 23 -> 162 fps (AVX-512), 18 -> 66 fps (AVX2).
// - Only the tap count is specialized: 4 (bicubic) and 6 (spline36) taps have paired-load kernels
//   (one unaligned load per tap k, from the even-phase source start + k, so the loads overlap; tap
//   pairs from them without interleave shuffles; the odd phase reuses them when it starts one pixel
//   later), the rest use the generic up2 loop.
// - Vertical: no phase assumption. Every output row reads its own coefficient row from the program;
//   the tap count is fixed at compile time (2, 3 or runtime).
// - Each source chroma row is upsampled horizontally once, into a ring of ring_rows rows (power of 2,
//   at least taps + 2) (RGB32 with AVX2 or NEON; NEON 8 bit 4:4:4 excepted, see UseFusedRows). The strip
//   path, kept for the rest, redoes the rows at the strip edges.
// - 8 bit, Intel only: adjacent ring rows are interleaved once as int16 pairs, so the vertical pass is madd
//   straight from the loads. Tried for 10-16 bit too: no gain with AVX2, ~5% slower with AVX-512.
//   NEON needs no pairs: vmlal_n_s16 multiplies a row by a scalar coefficient.
// - NEON (convert/aarch64/convert_yuv_to_rgb_fused_neon.cpp): the same arithmetic; above 8 bits the fused
//   multiply-adds equal the C float workflow as GCC/Clang contract it (-ffp-contract=fast for both).
// - 8 bit matrix in the row kernels without row pairs (4:4:4, 4:2:2, 2-tap and point vertical): when the luma
//   coefficient is the same for B, G and R (every standard matrix), y * Y + offsets is one madd of (Y, p) pairs
//   shared by the three channels (shared_y_matrix), 32 (AVX2) / 64 (AVX-512) pixels per step, point and average
//   chroma rows interleaved as bytes. Same integers as convert_yuv444_to_rgb32_avx2; else that arithmetic.
// - Rounding is the old chain's: each resizer pass rounds to the pixel type, 8 bit (sum + 8192) >> 14,
//   10-16 bit FPScale16 with the 16 bit pivot.
// - Above 8 bits the matrix is the float workflow of ConvertYUV444ToRGB: with a bit depth change to
//   full range RGB (full_scale_d, the default) the old chain used float too. Not an overflow
//   workaround (that is RGB->YUV 16 bit); the fused path requires full_scale_d to stay exact.
// - Output frames of 16 MB and more (64-byte aligned) are written with non-temporal stores. Measured
//   also with a display read right after it: faster, as such a frame does not fit the L3 anyway.
//   The 16 MB limit is an individual assumption of where non-temporal stores start to pay off, not
//   derived from the actual cache size (the test CPU, i7-11700, has 16 MB L3; 2160p RGB32 is 33 MB,
//   1080p 8 MB). Other CPUs may have a different break-even point.

#include <avs/config.h>
#ifdef AVS_WINDOWS
    #include <avs/win.h>
#else
    #include <avs/posix.h>
#endif
#include "convert_yuv_to_rgb_fused.h"
#include "convert_planar.h"
#include "convert_helper.h"
#include "../filters/resample.h"
#include "../core/internal.h"
#include <avs/alignment.h>
#include <algorithm>
#include <cstring>
#include <vector>

#ifdef INTEL_INTRINSICS
#include <xmmintrin.h>
#include "intel/convert_yuv_to_rgb_fused_avx2.h"
#ifdef INTEL_INTRINSICS_AVX512
#include "intel/convert_yuv_to_rgb_fused_avx512.h"
#endif
#include "intel/convert_planar_sse.h"
#include "intel/convert_planar_avx2.h"
#include "intel/convert_rgb_sse.h"
#include "intel/convert_rgb_avx2.h"
#elif defined(NEON_INTRINSICS)
#include "aarch64/convert_planar_neon.h"
#include "aarch64/convert_yuv_to_rgb_fused_neon.h"
#endif

// One row of the horizontal resizer pass, the arithmetic of resize_h_c_planar.
template<typename pixel_t, bool lessthan16bit>
static void fused_resize_h_row_c(pixel_t* dst, const pixel_t* src, const ResamplingProgram* p, int x_begin, int x_end, int limit)
{
  const int taps = p->filter_size_real;
  const int stride = p->filter_size;
  const short* coeff = p->pixel_coefficient + (size_t)x_begin * stride;
  constexpr int fp_bits = sizeof(pixel_t) == 1 ? FPScale8bits : FPScale16bits;
  for (int x = x_begin; x < x_end; x++) {
    const pixel_t* s = src + p->pixel_offset[x];
    int result = 1 << (fp_bits - 1);
    for (int k = 0; k < taps; k++) {
      int val = s[k];
      if constexpr (sizeof(pixel_t) == 2 && !lessthan16bit) // pivot to stay in signed domain
        val -= 32768;
      result += val * coeff[k];
    }
    if constexpr (sizeof(pixel_t) == 2 && !lessthan16bit)
      result += 32768 << FPScale16bits; // correct pivot back
    result >>= fp_bits;
    dst[x] = (pixel_t)(result > limit ? limit : result < 0 ? 0 : result);
    coeff += stride;
  }
}

// One output row of the vertical resizer pass (rows[k]: the source rows of the taps).
template<typename pixel_t, bool lessthan16bit>
static void fused_resize_v_row_c(pixel_t* dst, const pixel_t* const* rows, const short* coeff, int taps, int width, int limit)
{
  constexpr int fp_bits = sizeof(pixel_t) == 1 ? FPScale8bits : FPScale16bits;
  for (int x = 0; x < width; x++) {
    int result = 1 << (fp_bits - 1);
    for (int k = 0; k < taps; k++) {
      int val = rows[k][x];
      if constexpr (sizeof(pixel_t) == 2 && !lessthan16bit) // pivot to stay in signed domain
        val -= 32768;
      result += val * coeff[k];
    }
    if constexpr (sizeof(pixel_t) == 2 && !lessthan16bit)
      result += 32768 << FPScale16bits; // correct pivot back
    result >>= fp_bits;
    dst[x] = (pixel_t)(result > limit ? limit : result < 0 ? 0 : result);
  }
}

void ConvertYUVToPackedRGBFused::AnalyzeUp2(const ResamplingProgram* p, int width, Up2Info& info)
{
  info.ok = false;
  const int taps = p->filter_size_real;
  if (taps > 16 || width < 64)
    return;
  const int stride = p->filter_size;
  auto matches = [&](int x, int ref) {
    // pixel x has the phase of pixel ref (same parity): offset advances by (x - ref) / 2, same coefficients
    if (p->pixel_offset[x] - p->pixel_offset[ref] != (x - ref) / 2) return false;
    const short* a = p->pixel_coefficient + (size_t)x * stride;
    const short* b = p->pixel_coefficient + (size_t)ref * stride;
    for (int k = 0; k < taps; k++) if (a[k] != b[k]) return false;
    return true;
  };
  const int xm = (width / 2) & ~1; // reference pair from the middle
  int xb = xm, xe = xm + 2;
  while (xb >= 2 && matches(xb - 2, xm) && matches(xb - 1, xm + 1)) xb -= 2;
  while (xe + 2 <= width && matches(xe, xm) && matches(xe + 1, xm + 1)) xe += 2;
  const int xe_full = xe;
  xe = xb + (xe - xb) / 32 * 32;
  if (xe <= xb)
    return;
  info.ok = true;
  info.x_begin = xb;
  info.x_end = xe;
  info.x_end_full = xe_full;
  info.taps = taps;
  info.o_even = p->pixel_offset[xm] - xm / 2;
  info.o_odd = p->pixel_offset[xm + 1] - xm / 2;
  for (int k = 0; k < taps; k++) {
    info.c_even[k] = p->pixel_coefficient[(size_t)xm * stride + k];
    info.c_odd[k] = p->pixel_coefficient[(size_t)(xm + 1) * stride + k];
  }
}

bool ConvertYUVToPackedRGBFused::Supports(const VideoInfo& vi, int cpu)
{
  // The fused path has AVX2 and NEON kernels; elsewhere the generic chain with its SSE2 resizers is quicker.
#ifdef INTEL_INTRINSICS
  if (!(cpu & CPUF_AVX2))
    return false;
#elif defined(NEON_INTRINSICS)
  if (!(cpu & CPUF_ARM_NEON))
    return false;
#else
  AVS_UNUSED(cpu);
  return false;
#endif
  if (!vi.IsPlanar() || !(vi.IsYUV() || vi.IsYUVA()) || vi.IsY() || vi.IsYA())
    return false;
  if (vi.IsFloatSample())
    return false; // 32 and 16 bit float (BitsPerComponent() is 16 for half): generic chain
  const int bits = vi.BitsPerComponent();
  if (bits < 8 || bits > 16)
    return false;
  if (vi.Is440())
    // FilteredResize::CreateResize picks the pass order for the larger intermediate (quality): the first pass is the
    // one that enlarges the image more. 4:4:0 chroma (full width, half height) is therefore resized vertically
    // first. Each pass rounds to the pixel type, so the order changes the output; the fused path is H then V only.
    // (4:2:0 and 4:1:0: equal areas, H first; 4:2:2 and 4:1:1: H first.)
    return false;
  return true;
}

// Parts of this constructor duplicate the setup of the generic chain it replaces.
//
// Why: the fused path drives the resizer's programs and the matrix itself, row by row, instead of creating those filters.
//
// CAVEAT: these pairs must be changed together, or the output stops matching the generic chain:
// - matrix: ConvertYUV444ToRGB::ConvertYUV444ToRGB (convert_planar.cpp; matrix_parse_merge_with_props,
//   do_BuildMatrix_Yuv2Rgb with shift 13)
// - float matrix constants above 8 bits: convert_yuv_to_planarrgb_*_internal (get_bits_conv_constants, scale_f)
// - chroma placement defaults and offsets: ConvertToPlanarGeneric::Create / ConvertToPlanarGeneric::ConvertToPlanarGeneric
//   (chromaloc_default, GetChromaSitingOffsets, the ChrOffset formula, getResampler; interlaced: 4:2:0 only, the
//   height check, top field first whatever the parity of the clip is)
// - resizer setup: FilteredResize::CreateResize / CreateResizeH / CreateResizeV (skip rule for unneeded passes,
//   GetResamplingProgram arguments, H then V order; see Supports for 4:4:0)
//
// The "risk" of having a fused path is reasonable since we can achieve 2-7x speedups over the generic chain
ConvertYUVToPackedRGBFused::ConvertYUVToPackedRGBFused(PClip src, const char* matrix_name, const char* chromaloc_name,
  const AVSValue& chromaresample, const AVSValue& param1, const AVSValue& param2, const AVSValue& param3,
  bool interlaced, int _rgb_pixel_step, IScriptEnvironment* env)
  : GenericVideoFilter(src), rgb_pixel_step(_rgb_pixel_step),
  progH{ nullptr, nullptr }, progV{ { nullptr, nullptr }, { nullptr, nullptr } }, needH(false), needV(false), conv_function_a(nullptr),
  progHk{ nullptr, nullptr }, hresizer{ nullptr, nullptr }
{
  up2[0].ok = up2[1].ok = false;
  bits = vi.BitsPerComponent();
  pixelsize = vi.ComponentSize();
  copy_alpha = rgb_pixel_step == 4 && vi.IsYUVA();
  uv_width = vi.width >> vi.GetPlaneWidthSubsampling(PLANAR_U);
  // interlaced matters only for vertically subsampled chroma; as ConvertToPlanarGeneric, 4:2:0 only
  fields = interlaced && vi.Is420() ? 2 : 1;
  if (fields == 2 && (vi.height & 3))
    env->ThrowError("Convert: Cannot convert with interlaced=true if height isn't mod%d!", 4);
  height = vi.height / fields;
  uv_height = height >> vi.GetPlaneHeightSubsampling(PLANAR_U);

  auto frame0 = child->GetFrame(0, env);
  const AVSMap* props = env->getFramePropsRO(frame0);

  // matrix: as ConvertYUV444ToRGB
  int theMatrix, theColorRange;
  matrix_parse_merge_with_props(false /*in yuv*/, true /*out rgb*/, matrix_name, props, theMatrix, theColorRange, theOutColorRange, env);
  if (!do_BuildMatrix_Yuv2Rgb(theMatrix, theColorRange, theOutColorRange, 13, bits, /*ref*/matrix))
    env->ThrowError("ConvertToRGB: Unknown matrix.");

  {
    // as convert_yuv_to_planarrgb_avx2 (float workflow, full range target): coefficients times the scale
    bits_conv_constants cr;
    get_bits_conv_constants(cr, false, matrix.full_scale_d, matrix.full_scale_d, bits, 8);
    const float sc = cr.mul_factor;
    fmatrix.y_g = matrix.y_g_f * sc; fmatrix.u_g = matrix.u_g_f * sc; fmatrix.v_g = matrix.v_g_f * sc;
    fmatrix.y_b = matrix.y_b_f * sc; fmatrix.u_b = matrix.u_b_f * sc; fmatrix.v_b = matrix.v_b_f * sc;
    fmatrix.y_r = matrix.y_r_f * sc; fmatrix.u_r = matrix.u_r_f * sc; fmatrix.v_r = matrix.v_r_f * sc;
    fmatrix.offset_out = matrix.offset_out_f * sc;
    fmatrix.offset_in = matrix.offset_in;
  }

  if (bits != 8 && copy_alpha) {
    BitDepthConvFuncPtr f, fc;
#ifdef INTEL_INTRINSICS
    const int cpu = env->GetCPUFlags();
    get_convert_any_bits_functions(-1, bits, 8, true, true, !!(cpu & CPUF_SSE2), !!(cpu & CPUF_SSE4_1), !!(cpu & CPUF_AVX2),
      (cpu & CPUF_AVX512_BASE) == CPUF_AVX512_BASE, f, fc, conv_function_a);
#elif defined(NEON_INTRINSICS)
    get_convert_any_bits_functions(-1, bits, 8, true, true, !!(env->GetCPUFlags() & CPUF_ARM_NEON), f, fc, conv_function_a);
#else
    get_convert_any_bits_functions(-1, bits, 8, true, true, f, fc, conv_function_a);
#endif
  }

  // chroma upsampling: as ConvertToPlanarGeneric (4:4:4 target) + FilteredResize::CreateResize
  const int xsIn = 1 << vi.GetPlaneWidthSubsampling(PLANAR_U);
  const int ysIn = 1 << vi.GetPlaneHeightSubsampling(PLANAR_U);
  if (xsIn > 1 || ysIn > 1) {
    const int chromaloc_default = vi.Is410() ? ChromaLocation_e::AVS_CHROMA_TOP_LEFT : ChromaLocation_e::AVS_CHROMA_LEFT;
    int chromaloc = -1;
    chromaloc_parse_merge_with_props(vi, chromaloc_name, props, /*ref*/chromaloc, chromaloc_default, env);

    ResamplingFunction* filter = getResampler(chromaresample.AsString("bicubic"), param1, param2, param3, true, env);
    const bool P = !lstrcmpi(chromaresample.AsString(""), "point");
    auto ChrOffset = [P](int sIn, float dIn, int sOut, float dOut) {
      return P ? (dOut - dIn) / sIn : 0.5f + (dOut - dIn - 0.5f * sOut) / sIn;
    };

    float offX[2], offY[2][2]; // [plane], [field][plane]; U and V differ only for the 'dv' placement
    for (int p = 0; p < 2; p++) {
      ChromaSitingOffsets o;
      if (!GetChromaSitingOffsets(chromaloc, p == 1, xsIn, ysIn, o)) {
        delete filter;
        env->ThrowError("Convert: unsupported ChromaPlacement for input.");
      }
      offX[p] = ChrOffset(xsIn, o.x, 1, 0.0f);
      if (fields == 1)
        offY[0][p] = ChrOffset(ysIn, o.y, 1, 0.0f);
      else {
        offY[0][p] = ChrOffset(ysIn, o.ty, 1, 0.0f);
        offY[1][p] = ChrOffset(ysIn, o.by, 1, 0.0f);
      }
    }
    // same skip rule as CreateResizeH / CreateResizeV (subrange_width == target_width is false for xs > 1)
    needH = !(offX[0] == 0 && offX[1] == 0 && uv_width == vi.width);
    needV = !(offY[0][0] == 0 && offY[0][1] == 0 && uv_height == height); // fields: always, uv_height < height
    for (int p = 0; p < 2; p++) {
      if (needH) {
        if (p == 1 && offX[1] == offX[0]) progH[1] = nullptr; // shared
        else {
          progH[p] = filter->GetResamplingProgram(uv_width, offX[p], uv_width, vi.width, bits, 0.5, 0.5, env);
          resize_prepare_coeffs(progH[p], env, 1);
        }
      }
      for (int f = 0; needV && f < fields; f++) {
        if (p == 1 && offY[f][1] == offY[f][0]) progV[f][1] = nullptr; // shared
        else {
          progV[f][p] = filter->GetResamplingProgram(uv_height, offY[f][p], uv_height, height, bits, 0.5, 0.5, env);
          resize_prepare_coeffs(progV[f][p], env, 1);
        }
      }
    }
    for (int p = 0; p < 2; p++) {
      if (!progH[p])
        continue;
      if (vi.width == 2 * uv_width)
        AnalyzeUp2(progH[p], vi.width, up2[p]);
#if defined(INTEL_INTRINSICS) || defined(NEON_INTRINSICS)
      // no 2x pattern: the resizer's own kernel for the whole row, the same arithmetic as the C row
      if (!up2[p].ok) {
        progHk[p] = filter->GetResamplingProgram(uv_width, offX[p], uv_width, vi.width, bits, 0.5, 0.5, env);
        ResamplerH alt_mt;
        hresizer[p] = FilteredResizeH::GetResampler(env->GetCPUFlags(), pixelsize, bits, progHk[p], alt_mt, env);
      }
#endif
    }
    delete filter;
  }

  // strip height from the L2 size, like the horizontal resizer's stripes (max_scanlines): the rows of one strip
  // (luma, horizontally upsampled chroma, 4:4:4 chroma or planar RGB) should stay in half of the L2
  {
    size_t l2 = (size_t)env->GetEnvProperty(AEP_CACHESIZE_L2);
    if (l2 < 256 * 1024) l2 = 256 * 1024;
    const size_t row_bytes = (size_t)vi.width * pixelsize;
    // per output row: luma + 2 chroma rows (horizontal pass, 4:4:4 strip) + 3 planar RGB rows above 8 bits
    const size_t per_row = row_bytes * (1 + 2 + (pixelsize == 1 ? 0 : 3)) + 64;
    int rows = (int)(l2 / 2 / per_row);
    rows = std::max(8, std::min(256, rows & ~3));
    strip_rows = rows;
  }
  hbuf_rows = strip_rows;
  if (needV) {
    for (int i = 0; i < 2 * fields; i++) {
      const ResamplingProgram* pv = ProgV(i / 2, i & 1);
      for (int y0 = 0; y0 < height; y0 += strip_rows) {
        const int y1 = std::min(y0 + strip_rows, height);
        const int r0 = pv->pixel_offset[y0];
        const int r1 = std::min(pv->pixel_offset[y1 - 1] + pv->filter_size_real, uv_height);
        hbuf_rows = std::max(hbuf_rows, r1 - r0);
      }
    }
  }
  // fused row path: rows [off, off + taps] of each plane in the ring (one more for the last row pair)
  {
    int taps = 1;
    vpairs_ok = false;
    if (needV) {
      int taps_min = progV[0][0]->filter_size_real;
      for (int i = 0; i < 2 * fields; i++) {
        const int t = ProgV(i / 2, i & 1)->filter_size_real;
        taps = std::max(taps, t);
        taps_min = std::min(taps_min, t);
      }
#ifdef INTEL_INTRINSICS
      vpairs_ok = pixelsize == 1 && taps_min >= 3 && taps <= 16;
#endif // NEON: vmlal_n_s16 takes the rows as they are, no pairs needed
    }
    ring_rows = 2;
    while (ring_rows < taps + 2) ring_rows *= 2;
  }

  vi.pixel_type = rgb_pixel_step == 4 ? VideoInfo::CS_BGR32 : VideoInfo::CS_BGR24;
}

ConvertYUVToPackedRGBFused::~ConvertYUVToPackedRGBFused()
{
  for (int p = 0; p < 2; p++) {
    delete progH[p];
    delete progV[0][p];
    delete progV[1][p];
    delete progHk[p];
  }
}

template<typename pixel_t>
void ConvertYUVToPackedRGBFused::HRow(pixel_t* d, const pixel_t* s, int p, int cpu) const
{
  const int width = vi.width;
  const int limit = (1 << bits) - 1;
  const bool lessthan16bit = bits < 16;
  const ResamplingProgram* ph = progH[p] ? progH[p] : progH[0];
#if defined(INTEL_INTRINSICS) || defined(NEON_INTRINSICS)
  const Up2Info& u = up2[progH[p] ? p : 0];
#ifdef INTEL_INTRINSICS
  if ((cpu & CPUF_AVX2) && u.ok) {
    auto up2f = lessthan16bit ? fused_resize_h_up2_avx2<pixel_t, true> : fused_resize_h_up2_avx2<pixel_t, false>;
#ifdef INTEL_INTRINSICS_AVX512
    if ((cpu & CPUF_AVX512_BASE) == CPUF_AVX512_BASE)
      up2f = lessthan16bit ? fused_resize_h_up2_avx512<pixel_t, true> : fused_resize_h_up2_avx512<pixel_t, false>;
#endif
#else
  if ((cpu & CPUF_ARM_NEON) && u.ok) {
    auto up2f = lessthan16bit ? fused_resize_h_up2_neon<pixel_t, true> : fused_resize_h_up2_neon<pixel_t, false>;
#endif
    if (lessthan16bit) {
      fused_resize_h_row_c<pixel_t, true>(d, s, ph, 0, u.x_begin, limit);
      up2f(d, s, u.x_begin / 2, u.x_end / 2, u.o_even, u.o_odd, u.c_even, u.c_odd, u.taps, limit);
      if (u.x_end_full > u.x_end) // the last 32 of the range again, overlapping: the same values
        up2f(d, s, u.x_end_full / 2 - 16, u.x_end_full / 2, u.o_even, u.o_odd, u.c_even, u.c_odd, u.taps, limit);
      fused_resize_h_row_c<pixel_t, true>(d, s, ph, u.x_end_full, width, limit);
    }
    else {
      fused_resize_h_row_c<pixel_t, false>(d, s, ph, 0, u.x_begin, limit);
      up2f(d, s, u.x_begin / 2, u.x_end / 2, u.o_even, u.o_odd, u.c_even, u.c_odd, u.taps, limit);
      if (u.x_end_full > u.x_end) // the last 32 of the range again, overlapping: the same values
        up2f(d, s, u.x_end_full / 2 - 16, u.x_end_full / 2, u.o_even, u.o_odd, u.c_even, u.c_odd, u.taps, limit);
      fused_resize_h_row_c<pixel_t, false>(d, s, ph, u.x_end_full, width, limit);
    }
    return;
  }
  const int pk = progH[p] ? p : 0;
  if (hresizer[pk]) {
    // one row; the kernel may write up to 63 bytes past the row end, buf_pitch has 64 spare bytes
    hresizer[pk](reinterpret_cast<BYTE*>(d), reinterpret_cast<const BYTE*>(s), 0, 0, progHk[pk], width, 1, bits);
    return;
  }
#else
  AVS_UNUSED(cpu);
#endif
  if (lessthan16bit) fused_resize_h_row_c<pixel_t, true>(d, s, ph, 0, width, limit);
  else fused_resize_h_row_c<pixel_t, false>(d, s, ph, 0, width, limit);
}

bool ConvertYUVToPackedRGBFused::UseFusedRows(int cpu) const
{
#if defined(INTEL_INTRINSICS) || defined(NEON_INTRINSICS)
#ifdef INTEL_INTRINSICS
  const bool simd = (cpu & CPUF_AVX2) != 0;
#else
  // 8 bit 4:4:4 (no resampling): the strip path hands the source rows to convert_yv24_to_rgb_neon, which was ~6%
  // quicker than the row kernel on the RPi 5 (Cortex-A76)
  const bool simd = (cpu & CPUF_ARM_NEON) != 0 && !(pixelsize == 1 && !needH && !needV);
#endif
  // above 8 bits: when the planar kernel would take the float workflow (full range RGB), whose arithmetic it repeats
  if (rgb_pixel_step != 4 || !simd || !(pixelsize == 1 || matrix.full_scale_d))
    return false;
  for (int i = 0; needV && i < 2 * fields; i++)
    if (ProgV(i / 2, i & 1)->filter_size_real > 16)
      return false;
  return true;
#else
  AVS_UNUSED(cpu);
  return false;
#endif
}

#if defined(INTEL_INTRINSICS) || defined(NEON_INTRINSICS)
// RGB32, AVX2 / NEON: row by row. The vertical chroma pass is done inside the matrix kernel (no 4:4:4 rows); the
// horizontally upsampled chroma rows are kept in a ring, so each source row is upsampled once.
// Why the ring: with a T tap vertical filter each source chroma row feeds about T output rows (2x upscale: T rows
// of 2 output rows each). Without it every output row would upsample its T source rows again (4 taps: 4 H passes
// per output row instead of 0.5). The ring holds the last ring_rows rows (power of 2, >= taps + 2, so a row index
// maps to its slot with & mask); the rows are reused while they stay in L1/L2, and no 4:4:4 frame is written.
//
// The same technique elsewhere:
// - the text halo in PreRendered::make_outline (core/info.cpp) keeps the horizontally widened bitmap lines
//   in a 3-line circular buffer, each line widened once for its 3 output lines
// - GeneralConvolution's 16 bit float path (do_conv_float16, filters/convolution.cpp) widens each source row
//   once into a ring.
template<typename pixel_t>
void ConvertYUVToPackedRGBFused::ProcessFusedRows(int field, const BYTE* srcY, const BYTE* srcU, const BYTE* srcV, const BYTE* srcA,
  int pitchY, int pitchUV, int pitchA, BYTE* dst_base, int dst_pitch,
  BYTE* ring, BYTE* pairs, BYTE* a8row, int buf_pitch, int cpu) const
{
  const int width = vi.width;
#ifdef INTEL_INTRINSICS_AVX512
  const bool avx512 = (cpu & CPUF_AVX512_BASE) == CPUF_AVX512_BASE;
#else
  const bool avx512 = false;
#endif
  // 8 bit, 3 or more vertical taps: each pair of neighbouring rows interleaved once (int16 pairs), the kernel takes
  // them straight into madd; a pair serves several output rows. (Above 8 bits it gave nothing: the float matrix
  // dominates there and the pair rows double the data.)
  const bool use_pairs = sizeof(pixel_t) == 1 && vpairs_ok;
  // Non-temporal stores for frames of 16 MB and more (a normal store reads each line first; NT stores skip that and
  // do not push other data out of the cache). The 16 MB limit is an arbitrary choice: our guess of where NT stores
  // start to pay off, not derived from the actual L3 size (the test CPU has 16 MB L3; 2160p RGB32 is 33 MB and was
  // faster with NT stores even with a display read right after; 1080p, 8 MB, uses normal stores).
  // stream is a runtime bool in the kernels: the test inside the loop is perfectly predicted; as a template
  // parameter (two loop copies) it measured the same (2160p and 1080p, AVX2 and AVX-512, 2026-12).
#ifdef INTEL_INTRINSICS
  const bool stream = (size_t)dst_pitch * height * fields >= ((size_t)16 << 20) &&
    ((reinterpret_cast<uintptr_t>(dst_base) | (uintptr_t)dst_pitch) & 63) == 0; // 64: the AVX-512 streams need it
#else
  AVS_UNUSED(avx512);
  AVS_UNUSED(dst_pitch);
#endif
  static const short unit_coeff[1] = { (short)(1 << (sizeof(pixel_t) == 1 ? FPScale8bits : FPScale16bits)) };
  const int mask = ring_rows - 1;
  const size_t pair_pitch = (size_t)4 * buf_pitch;
  const BYTE* srcC[2] = { srcU, srcV };
  int next_h[2] = { 0, 0 }, next_pair[2] = { 0, 0 };

  auto ring_row = [&](int p, int r) { return ring + ((size_t)p * ring_rows + (r & mask)) * buf_pitch; };
  auto pair_row = [&](int p, int r) { return pairs + ((size_t)p * ring_rows + (r & mask)) * pair_pitch; };
  auto chroma_row = [&](int p, int r) -> const BYTE* {
    return needH ? ring_row(p, r) : srcC[p] + (size_t)pitchUV * r;
  };
  // horizontally upsampled rows [r_begin, r_end) of plane p in the ring
  auto ensure_rows = [&](int p, int r_begin, int r_end) {
    if (!needH) return;
    for (int r = std::max(next_h[p], r_begin); r < r_end; r++)
      HRow<pixel_t>(reinterpret_cast<pixel_t*>(ring_row(p, r)), reinterpret_cast<const pixel_t*>(srcC[p] + (size_t)pitchUV * r), p, cpu);
    next_h[p] = std::max(next_h[p], r_end);
  };

  for (int y = 0; y < height; y++) {
    const BYTE* rows[2][16];
    const short* coeff[2];
    int taps[2];
    for (int p = 0; p < 2; p++) {
      if (needV) {
        const ResamplingProgram* pv = ProgV(field, p);
        const int off = pv->pixel_offset[y];
        taps[p] = pv->filter_size_real;
        coeff[p] = pv->pixel_coefficient + (size_t)y * pv->filter_size;
        // a row past the end has a zero coefficient: any valid row is fine there
        const int need_end = std::min(off + taps[p] + (use_pairs ? 1 : 0), uv_height);
        ensure_rows(p, off, need_end);
        if (use_pairs) {
          const int pair_end = need_end == uv_height ? uv_height : need_end - 1;
#ifdef INTEL_INTRINSICS
          for (int r = std::max(next_pair[p], off); r < pair_end; r++) {
            BYTE* pd = pair_row(p, r);
            const BYTE* pa = chroma_row(p, r);
            const BYTE* pb = chroma_row(p, std::min(r + 1, uv_height - 1));
#ifdef INTEL_INTRINSICS_AVX512
            if (avx512) build_vpair_row_avx512(pd, pa, pb, width);
            else
#endif
            build_vpair_row_avx2(pd, pa, pb, width);
          }
#endif
          next_pair[p] = std::max(next_pair[p], pair_end);
          for (int t = 0; 2 * t < taps[p]; t++)
            rows[p][t] = pair_row(p, std::min(off + 2 * t, uv_height - 1));
        }
        else {
          for (int k = 0; k < taps[p]; k++)
            rows[p][k] = chroma_row(p, std::min(off + k, uv_height - 1));
        }
      }
      else {
        ensure_rows(p, y, y + 1);
        taps[p] = 1;
        coeff[p] = unit_coeff; // direct
        rows[p][0] = chroma_row(p, y);
      }
    }
    BYTE* d = dst_base + (size_t)dst_pitch * (height - 1 - y);
    const BYTE* ya = srcY + (size_t)pitchY * y;
    const BYTE* aa = copy_alpha ? srcA + (size_t)pitchA * y : nullptr;
    if constexpr (sizeof(pixel_t) == 1) {
#ifdef NEON_INTRINSICS
      if (copy_alpha)
        convert_yuv_vtaps_to_rgb32_neon<true>(d, ya, rows[0], rows[1], coeff[0], coeff[1], taps[0], taps[1], aa, width, matrix);
      else
        convert_yuv_vtaps_to_rgb32_neon<false>(d, ya, rows[0], rows[1], coeff[0], coeff[1], taps[0], taps[1], aa, width, matrix);
#else
      if (use_pairs) {
#ifdef INTEL_INTRINSICS_AVX512
        if (avx512) {
          if (copy_alpha)
            convert_yuv_vpairs_to_rgb32_avx512<true>(d, ya, rows[0], rows[1], coeff[0], coeff[1], taps[0], taps[1], aa, width, matrix, stream);
          else
            convert_yuv_vpairs_to_rgb32_avx512<false>(d, ya, rows[0], rows[1], coeff[0], coeff[1], taps[0], taps[1], aa, width, matrix, stream);
          continue;
        }
#endif
        if (copy_alpha)
          convert_yuv_vpairs_to_rgb32_avx2<true>(d, ya, rows[0], rows[1], coeff[0], coeff[1], taps[0], taps[1], aa, width, matrix, stream);
        else
          convert_yuv_vpairs_to_rgb32_avx2<false>(d, ya, rows[0], rows[1], coeff[0], coeff[1], taps[0], taps[1], aa, width, matrix, stream);
        continue;
      }
#ifdef INTEL_INTRINSICS_AVX512
      if (avx512) {
        if (copy_alpha)
          convert_yuv_vtaps_to_rgb32_avx512<true>(d, ya, rows[0], rows[1], coeff[0], coeff[1], taps[0], taps[1], aa, width, matrix, stream);
        else
          convert_yuv_vtaps_to_rgb32_avx512<false>(d, ya, rows[0], rows[1], coeff[0], coeff[1], taps[0], taps[1], aa, width, matrix, stream);
        continue;
      }
#endif
      if (copy_alpha)
        convert_yuv_vtaps_to_rgb32_avx2<true>(d, ya, rows[0], rows[1], coeff[0], coeff[1], taps[0], taps[1], aa, width, matrix, stream);
      else
        convert_yuv_vtaps_to_rgb32_avx2<false>(d, ya, rows[0], rows[1], coeff[0], coeff[1], taps[0], taps[1], aa, width, matrix, stream);
#endif
    }
    else {
      const BYTE* a8 = nullptr;
      if (copy_alpha) { // alpha to 8 bit by the ConvertBits function of ConvertYUV444ToRGB
        conv_function_a(aa, a8row, width * 2, 1, pitchA, buf_pitch, bits, 8, -1);
        a8 = a8row;
      }
      auto u16 = [](const BYTE* const* r) { return reinterpret_cast<const uint16_t* const*>(r); };
      const uint16_t* y16 = reinterpret_cast<const uint16_t*>(ya);
      // the kernel for <lessthan16bit, hasAlpha>
#ifdef NEON_INTRINSICS
      using KN = void(*)(BYTE*, const uint16_t*, const uint16_t* const*, const uint16_t* const*, const short*, const short*,
        int, int, const BYTE*, int, const FusedFloatMatrix&, int);
      static const KN k_neon[4] = {
        convert_yuv16_vtaps_to_rgb32_neon<false, false>, convert_yuv16_vtaps_to_rgb32_neon<false, true>,
        convert_yuv16_vtaps_to_rgb32_neon<true, false>, convert_yuv16_vtaps_to_rgb32_neon<true, true> };
      k_neon[(bits < 16 ? 2 : 0) + (copy_alpha ? 1 : 0)](d, y16, u16(rows[0]), u16(rows[1]), coeff[0], coeff[1], taps[0], taps[1], a8, width, fmatrix, bits);
#else
      using K16 = void(*)(BYTE*, const uint16_t*, const uint16_t* const*, const uint16_t* const*, const short*, const short*,
        int, int, const BYTE*, int, const FusedFloatMatrix&, int, bool);
      const int ki = (bits < 16 ? 2 : 0) + (copy_alpha ? 1 : 0);
      static const K16 k_avx2[4] = {
        convert_yuv16_vtaps_to_rgb32_avx2<false, false>, convert_yuv16_vtaps_to_rgb32_avx2<false, true>,
        convert_yuv16_vtaps_to_rgb32_avx2<true, false>, convert_yuv16_vtaps_to_rgb32_avx2<true, true> };
      K16 k = k_avx2[ki];
#ifdef INTEL_INTRINSICS_AVX512
      static const K16 k_avx512[4] = {
        convert_yuv16_vtaps_to_rgb32_avx512<false, false>, convert_yuv16_vtaps_to_rgb32_avx512<false, true>,
        convert_yuv16_vtaps_to_rgb32_avx512<true, false>, convert_yuv16_vtaps_to_rgb32_avx512<true, true> };
      if (avx512) k = k_avx512[ki];
#endif
      k(d, y16, u16(rows[0]), u16(rows[1]), coeff[0], coeff[1], taps[0], taps[1], a8, width, fmatrix, bits, stream);
#endif
    }
  }
#ifdef INTEL_INTRINSICS
  if (stream)
    _mm_sfence();
#endif
}
#endif

template<typename pixel_t>
void ConvertYUVToPackedRGBFused::ProcessStrip(int field, int y0, int y1, const BYTE* srcY, const BYTE* srcU, const BYTE* srcV, const BYTE* srcA,
  int pitchY, int pitchUV, int pitchA, BYTE* dst_base, int dst_pitch,
  BYTE* hbuf, BYTE* u444, BYTE* v444, BYTE* rgbp, int buf_pitch, int cpu) const
{
  const int width = vi.width;
  const int rows = y1 - y0;
  const int limit = (1 << bits) - 1;
  const bool lessthan16bit = bits < 16;

  // 1. chroma to 4:4:4 for output rows y0..y1-1
  const BYTE* uv444[2];
  int uv444_pitch;
  if (!needH && !needV) {
    uv444[0] = srcU + (size_t)pitchUV * y0;
    uv444[1] = srcV + (size_t)pitchUV * y0;
    uv444_pitch = pitchUV;
  }
  else {
    for (int p = 0; p < 2; p++) {
      const BYTE* srcC = p == 0 ? srcU : srcV;
      BYTE* hb = hbuf + (size_t)p * hbuf_rows * buf_pitch;
      const ResamplingProgram* pv = needV ? ProgV(field, p) : nullptr;

      int r0, r1;
      if (needV) {
        r0 = pv->pixel_offset[y0];
        r1 = std::min(pv->pixel_offset[y1 - 1] + pv->filter_size_real, uv_height);
      }
      else {
        r0 = y0;
        r1 = y1;
      }
      // horizontal pass of source chroma rows r0..r1-1
      const BYTE* hrow0;
      int hpitch;
      if (needH) {
        for (int r = r0; r < r1; r++) {
          const pixel_t* s = reinterpret_cast<const pixel_t*>(srcC + (size_t)pitchUV * r);
          pixel_t* d = reinterpret_cast<pixel_t*>(hb + (size_t)(r - r0) * buf_pitch);
          HRow<pixel_t>(d, s, p, cpu);
        }
        hrow0 = hb;
        hpitch = buf_pitch;
      }
      else {
        hrow0 = srcC + (size_t)pitchUV * r0;
        hpitch = pitchUV;
      }
      // vertical pass
      if (needV) {
        BYTE* out = p == 0 ? u444 : v444;
        const int taps = pv->filter_size_real;
        std::vector<const pixel_t*> rowp(taps); // no fixed limit: lanczos, blackman, sinc go up to 200-300 taps
        for (int y = y0; y < y1; y++) {
          const int off = pv->pixel_offset[y];
          for (int k = 0; k < taps; k++) {
            const int r = std::min(off + k, r1 - 1); // a row past the end has a zero coefficient
            rowp[k] = reinterpret_cast<const pixel_t*>(hrow0 + (size_t)hpitch * (r - r0));
          }
          pixel_t* d = reinterpret_cast<pixel_t*>(out + (size_t)(y - y0) * buf_pitch);
          const short* coeff = pv->pixel_coefficient + (size_t)y * pv->filter_size;
#ifdef INTEL_INTRINSICS
          if (cpu & CPUF_AVX2) {
            if (lessthan16bit) fused_resize_v_row_avx2<pixel_t, true>(d, rowp.data(), coeff, taps, width, limit);
            else fused_resize_v_row_avx2<pixel_t, false>(d, rowp.data(), coeff, taps, width, limit);
            continue;
          }
#endif
          if (lessthan16bit) fused_resize_v_row_c<pixel_t, true>(d, rowp.data(), coeff, taps, width, limit);
          else fused_resize_v_row_c<pixel_t, false>(d, rowp.data(), coeff, taps, width, limit);
        }
        uv444[p] = out;
        uv444_pitch = buf_pitch;
      }
      else {
        uv444[p] = hrow0;
        uv444_pitch = hpitch;
      }
    }
  }

  const BYTE* y_strip = srcY + (size_t)pitchY * y0;
  const BYTE* a_strip = srcA ? srcA + (size_t)pitchA * y0 : nullptr;

  // 2. matrix + packing. Packed RGB is bottom-up.
  if constexpr (sizeof(pixel_t) == 1) {
    // the kernels of ConvertYUV444ToRGB, which start at the last row: give the top of the strip's area
    BYTE* d = dst_base + (size_t)dst_pitch * (height - y1);
    const int pA = copy_alpha ? pitchA : 0;
#ifdef INTEL_INTRINSICS
    if (cpu & CPUF_AVX2) {
      if (rgb_pixel_step == 4) {
        if (copy_alpha) convert_yuv444_to_rgb32_avx2<true>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
        else convert_yuv444_to_rgb32_avx2<false>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
      }
      else convert_yv24_to_rgb_avx2<3, false>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
      return;
    }
    if (cpu & CPUF_SSE2) {
      if (rgb_pixel_step == 4) {
        if (copy_alpha) convert_yv24_to_rgb_sse2<4, true>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
        else convert_yv24_to_rgb_sse2<4, false>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
      }
      else if (cpu & CPUF_SSSE3)
        convert_yv24_to_rgb_ssse3<3, false>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
      else
        convert_yv24_to_rgb_sse2<3, false>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
      return;
    }
#ifdef X86_32
    if (!copy_alpha && (cpu & CPUF_MMX)) {
      if (rgb_pixel_step == 4) convert_yv24_to_rgb_mmx<4>(d, y_strip, uv444[0], uv444[1], dst_pitch, pitchY, uv444_pitch, width, rows, matrix);
      else convert_yv24_to_rgb_mmx<3>(d, y_strip, uv444[0], uv444[1], dst_pitch, pitchY, uv444_pitch, width, rows, matrix);
      return;
    }
#endif
#elif defined(NEON_INTRINSICS)
    if (cpu & CPUF_ARM_NEON) {
      if (rgb_pixel_step == 4) {
        if (copy_alpha) convert_yv24_to_rgb_neon<4, true>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
        else convert_yv24_to_rgb_neon<4, false>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
      }
      else convert_yv24_to_rgb_neon<3, false>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
      return;
    }
#endif
    if (rgb_pixel_step == 4) {
      if (copy_alpha) convert_yv24_to_rgb_c<4, true>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
      else convert_yv24_to_rgb_c<4, false>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
    }
    else convert_yv24_to_rgb_c<3, false>(d, y_strip, uv444[0], uv444[1], a_strip, dst_pitch, pitchY, uv444_pitch, pA, width, rows, matrix);
  }
  else {
    // above 8 bits: as ConvertYUV444ToRGB to 8 bit planar RGB, then PlanarRGBtoPackedRGB
    BYTE* const planes[3] = { rgbp, rgbp + (size_t)strip_rows * buf_pitch, rgbp + (size_t)2 * strip_rows * buf_pitch };
    BYTE* dstp[3] = { planes[0], planes[1], planes[2] }; // the kernels move these pointers
    BYTE* dstpA = rgbp + (size_t)3 * strip_rows * buf_pitch;
    int dstPitch[3] = { buf_pitch, buf_pitch, buf_pitch };
    const BYTE* srcp[3] = { y_strip, uv444[0], uv444[1] };
    const int srcPitch[3] = { pitchY, uv444_pitch, uv444_pitch };
    bool done = false;
#ifdef INTEL_INTRINSICS
    if (cpu & CPUF_AVX2) {
      if (bits < 16) convert_yuv_to_planarrgb_avx2<ConversionDirection::YUV_TO_RGB, uint16_t, true>(dstp, dstPitch, srcp, srcPitch, width, rows, matrix, bits, 8, false);
      else convert_yuv_to_planarrgb_avx2<ConversionDirection::YUV_TO_RGB, uint16_t, false>(dstp, dstPitch, srcp, srcPitch, width, rows, matrix, bits, 8, false);
      done = true;
    }
    else if (cpu & CPUF_SSE2) {
      if (bits < 16) convert_yuv_to_planarrgb_sse2<ConversionDirection::YUV_TO_RGB, uint16_t, true>(dstp, dstPitch, srcp, srcPitch, width, rows, matrix, bits, 8, false);
      else convert_yuv_to_planarrgb_sse2<ConversionDirection::YUV_TO_RGB, uint16_t, false>(dstp, dstPitch, srcp, srcPitch, width, rows, matrix, bits, 8, false);
      done = true;
    }
#endif
    if (!done) {
      if (bits < 16) convert_yuv_to_planarrgb_c<ConversionDirection::YUV_TO_RGB, uint16_t, true>(dstp, dstPitch, srcp, srcPitch, width, rows, matrix, bits, 8, false);
      else convert_yuv_to_planarrgb_c<ConversionDirection::YUV_TO_RGB, uint16_t, false>(dstp, dstPitch, srcp, srcPitch, width, rows, matrix, bits, 8, false);
    }
    if (copy_alpha)
      conv_function_a(a_strip, dstpA, width * 2, rows, pitchA, buf_pitch, bits, 8, -1);

    // pack; the first image row of the strip is the highest address
    BYTE* d = dst_base + (size_t)dst_pitch * (height - 1 - y0);
    if (rgb_pixel_step == 4) {
      const BYTE* sp[4] = { planes[0], planes[1], planes[2], copy_alpha ? dstpA : nullptr };
      int spitch[4] = { buf_pitch, buf_pitch, buf_pitch, copy_alpha ? buf_pitch : 0 };
#ifdef INTEL_INTRINSICS
      if (cpu & CPUF_AVX2) {
        if (copy_alpha) convert_rgbp_to_rgba_avx2<uint8_t, true>(sp, d, spitch, dst_pitch, width, rows);
        else convert_rgbp_to_rgba_avx2<uint8_t, false>(sp, d, spitch, dst_pitch, width, rows);
        return;
      }
      if (cpu & CPUF_SSE2) {
        if (copy_alpha) convert_rgbp_to_rgba_sse2<uint8_t, true>(sp, d, spitch, dst_pitch, width, rows);
        else convert_rgbp_to_rgba_sse2<uint8_t, false>(sp, d, spitch, dst_pitch, width, rows);
        return;
      }
#endif
      for (int y = 0; y < rows; y++) {
        const BYTE* g = sp[0] + (size_t)y * buf_pitch;
        const BYTE* b = sp[1] + (size_t)y * buf_pitch;
        const BYTE* r = sp[2] + (size_t)y * buf_pitch;
        const BYTE* a = copy_alpha ? sp[3] + (size_t)y * buf_pitch : nullptr;
        BYTE* o = d - (size_t)dst_pitch * y;
        for (int x = 0; x < width; x++) {
          o[x * 4 + 0] = b[x]; o[x * 4 + 1] = g[x]; o[x * 4 + 2] = r[x]; o[x * 4 + 3] = a ? a[x] : 255;
        }
      }
    }
    else {
      for (int y = 0; y < rows; y++) {
        const BYTE* g = planes[0] + (size_t)y * buf_pitch;
        const BYTE* b = planes[1] + (size_t)y * buf_pitch;
        const BYTE* r = planes[2] + (size_t)y * buf_pitch;
        BYTE* o = d - (size_t)dst_pitch * y;
        for (int x = 0; x < width; x++) {
          o[x * 3 + 0] = b[x]; o[x * 3 + 1] = g[x]; o[x * 3 + 2] = r[x];
        }
      }
    }
  }
}

PVideoFrame __stdcall ConvertYUVToPackedRGBFused::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame src = child->GetFrame(n, env);
  PVideoFrame dst = env->NewVideoFrameP(vi, &src);

  auto props = env->getFramePropsRW(dst);
  update_Matrix_and_ColorRange(props, Matrix_e::AVS_MATRIX_RGB, theOutColorRange, env);
  update_ChromaLocation(props, -1, env);

  const int cpu = env->GetCPUFlags();
  const int buf_pitch = AlignNumber(vi.width * pixelsize + 64, 64);
  // field f: rows f, f + 2, ... of the source; packed RGB is bottom-up, there the bottom field has the first row
  struct Image { const BYTE *Y, *U, *V, *A; BYTE* rgb; } image[2];
  for (int f = 0; f < fields; f++) {
    image[f].Y = src->GetReadPtr(PLANAR_Y) + (size_t)f * src->GetPitch(PLANAR_Y);
    image[f].U = src->GetReadPtr(PLANAR_U) + (size_t)f * src->GetPitch(PLANAR_U);
    image[f].V = src->GetReadPtr(PLANAR_V) + (size_t)f * src->GetPitch(PLANAR_V);
    image[f].A = copy_alpha ? src->GetReadPtr(PLANAR_A) + (size_t)f * src->GetPitch(PLANAR_A) : nullptr;
  }
  image[0].rgb = image[1].rgb = dst->GetWritePtr();
  if (fields == 2)
    image[0].rgb += dst->GetPitch();
  const int pitchY = src->GetPitch(PLANAR_Y) * fields;
  const int pitchUV = src->GetPitch(PLANAR_U) * fields;
  const int pitchA = copy_alpha ? src->GetPitch(PLANAR_A) * fields : 0;
  const int dst_pitch = dst->GetPitch() * fields;
  BYTE* buf;

#if defined(INTEL_INTRINSICS) || defined(NEON_INTRINSICS)
  if (UseFusedRows(cpu)) {
    // ring of horizontally upsampled chroma rows (2 planes), interleaved row pairs (8 bit), alpha row in 8 bit
    const size_t ring_size = (size_t)2 * ring_rows * buf_pitch;
    const size_t pairs_size = vpairs_ok ? (size_t)2 * ring_rows * 4 * buf_pitch : 0;
    buf = static_cast<BYTE*>(env->Allocate(ring_size + pairs_size + buf_pitch, 64, AVS_POOLED_ALLOC));
    if (!buf)
      env->ThrowError("ConvertToRGB: could not reserve memory.");
    BYTE* ring = buf;
    BYTE* pairs = ring + ring_size;
    BYTE* a8row = pairs + pairs_size;
    for (int f = 0; f < fields; f++) {
      const Image& i = image[f];
      if (pixelsize == 1)
        ProcessFusedRows<uint8_t>(f, i.Y, i.U, i.V, i.A, pitchY, pitchUV, pitchA, i.rgb, dst_pitch, ring, pairs, a8row, buf_pitch, cpu);
      else
        ProcessFusedRows<uint16_t>(f, i.Y, i.U, i.V, i.A, pitchY, pitchUV, pitchA, i.rgb, dst_pitch, ring, pairs, a8row, buf_pitch, cpu);
    }
    env->Free(buf);
    return dst;
  }
#endif

  // horizontally upsampled chroma (2 planes), 4:4:4 chroma strip (2 planes), above 8 bits: planar RGBA 8 bit strip
  const size_t hbuf_size = (size_t)2 * hbuf_rows * buf_pitch;
  const size_t uv_size = (size_t)strip_rows * buf_pitch;
  const size_t rgbp_size = pixelsize == 1 ? 0 : (size_t)4 * strip_rows * buf_pitch;
  const size_t total = hbuf_size + 2 * uv_size + rgbp_size;
  buf = static_cast<BYTE*>(env->Allocate(total, 64, AVS_POOLED_ALLOC));
  if (!buf)
    env->ThrowError("ConvertToRGB: could not reserve memory.");
  BYTE* hbuf = buf;
  BYTE* u444 = hbuf + hbuf_size;
  BYTE* v444 = u444 + uv_size;
  BYTE* rgbp = v444 + uv_size;

  for (int f = 0; f < fields; f++) {
    const Image& i = image[f];
    for (int y0 = 0; y0 < height; y0 += strip_rows) {
      const int y1 = std::min(y0 + strip_rows, height);
      if (pixelsize == 1)
        ProcessStrip<uint8_t>(f, y0, y1, i.Y, i.U, i.V, i.A, pitchY, pitchUV, pitchA, i.rgb, dst_pitch, hbuf, u444, v444, rgbp, buf_pitch, cpu);
      else
        ProcessStrip<uint16_t>(f, y0, y1, i.Y, i.U, i.V, i.A, pitchY, pitchUV, pitchA, i.rgb, dst_pitch, hbuf, u444, v444, rgbp, buf_pitch, cpu);
    }
  }

  env->Free(buf);
  return dst;
}
