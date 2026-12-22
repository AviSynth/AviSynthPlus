// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// Fused planar YUV(A) 8-16 bit -> packed RGB24/RGB32 conversion.
//
// Gives the same output as the generic chain it replaces:
//   ConvertToYUV444 (chroma upsampled by the resizer: horizontal pass, then vertical pass)
//   -> ConvertYUV444ToRGB (8 bit: integer matrix; above 8 bits: float matrix to 8 bit planar RGB) -> packing.
// It uses the resizer's own coefficient programs and the same integer arithmetic, but works row by row
// (RGB32 with AVX2 or NEON: a ring of horizontally upsampled chroma rows, the vertical pass inside the matrix kernel) or
// on strips of rows (the rest): no 4:4:4 frame, no planar RGB frame, the intermediate rows stay in the cache.
//
// Use case: display. GUIs convert every shown frame with ConvertToRGB32, so its speed decides realtime
// playback. The generic chain was 3-4x slower than a direct converter at 2160p; this one is fast enough
// that no third-party plugin is needed for it.
//
// History: classic AviSynth had direct 8 bit paths from the YV12/YUY2 era (YV12 or YUY2 -> RGB with
// fixed chroma interpolation, ignoring chroma placement and the resizer choice). They were inexact and
// were removed in 390ef1d8 (2026-03-02, YUY2 became a container of YV16); since then every YUV -> RGB
// went through the generic chain above. This is again a direct path, but a general and exact one.
//
// Covers: planar YUV(A) 8-16 bit, 4:2:0, 4:2:2, 4:4:4, 4:1:1, 4:1:0 (any chroma placement and chroma
// resizer), 4:2:0 also with interlaced=true. Not covered, generic chain: float, 4:4:0 (vertical chroma pass first
// there), CPUs without AVX2 (x86) or NEON (aarch64). The fast row path is RGB32 only, above 8 bits only to full range
// RGB (the float workflow of the old chain); RGB24 and limited range RGB use the strip path.
// No 4:4:4 and no planar RGB intermediate frame.
//
// interlaced=true: the frame is converted as two images, one per field: double pitch, half height. Only the vertical
// chroma program differs: the chroma rows of the two fields have different offsets (GetChromaSitingOffsets, ty / by).

#ifndef __Convert_YUV_To_RGB_Fused_H__
#define __Convert_YUV_To_RGB_Fused_H__

#include <avisynth.h>
#include "convert_matrix.h"
#include "convert_bits.h"
#include "../filters/resample_functions.h"
#include "intel/convert_yuv_to_rgb_fused_avx2.h" // FusedFloatMatrix (plain struct)

class ConvertYUVToPackedRGBFused : public GenericVideoFilter
{
public:
  // vi: the source. True if the fused path gives the same result as the generic chain for it, and has fast code
  // for the CPU (AVX2, NEON).
  static bool Supports(const VideoInfo& vi, int cpu);

  ConvertYUVToPackedRGBFused(PClip src, const char* matrix_name, const char* chromaloc_name,
    const AVSValue& chromaresample, const AVSValue& param1, const AVSValue& param2, const AVSValue& param3,
    bool interlaced, int rgb_pixel_step, IScriptEnvironment* env);
  ~ConvertYUVToPackedRGBFused() override;

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override;

  int __stdcall SetCacheHints(int cachehints, int frame_range) override {
    AVS_UNUSED(frame_range);
    return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
  }

private:
  int theOutColorRange;
  ConversionMatrix matrix;
  FusedFloatMatrix fmatrix; // above 8 bits, full range RGB: the float workflow constants
  int rgb_pixel_step; // 3: RGB24, 4: RGB32
  int bits;           // source bit depth, 8-16
  int pixelsize;
  bool copy_alpha;    // RGB32 from YUVA

  // The images converted one after the other: 1 (the frame), or 2 (top and bottom field: interlaced 4:2:0)
  int fields;
  int height;         // rows of one of them: vi.height / fields

  // chroma upsampling, [0]: U, [1]: V (they differ only for the 'dv' placement)
  ResamplingProgram* progH[2];
  ResamplingProgram* progV[2][2]; // [field][plane]
  bool needH, needV;
  int uv_width, uv_height;        // uv_height: chroma rows of the frame or of one field
  int strip_rows;     // output rows per strip
  int hbuf_rows;      // horizontally upsampled chroma rows per strip and plane, at most
  BitDepthConvFuncPtr conv_function_a; // alpha to 8 bit, above 8 bits

  // 2x horizontal upsampling: in the inner part the program repeats with period 2 (same coefficients for every
  // even and every odd output pixel, offsets advancing by one source pixel); SIMD there, C at the edges
  struct Up2Info {
    bool ok;
    int x_begin, x_end; // even; the SIMD part [x_begin, x_end), its length a multiple of 32
    int x_end_full;     // even; the end of the period-2 range. [x_end_full - 32, x_end_full) is one more SIMD block,
                        // overlapping the previous one (same values): only the true edges are left to C
    int o_even, o_odd;  // source offset of output pixel 2i is i + o_even, of 2i+1 i + o_odd
    int taps;
    short c_even[16], c_odd[16];
  } up2[2];

  // Rows without the 2x pattern (4:1:1, 4:1:0, ...): the horizontal resizer's own SIMD kernel, one row per call,
  // on its own copy of the program (GetResampler pads and may reorder the coefficients for that kernel).
  typedef void (*ResizerHFn)(BYTE* dst, const BYTE* src, int dst_pitch, int src_pitch, ResamplingProgram* program,
    int width, int target_height, int bits_per_pixel);
  // The pair matches FilteredResizeH's resampling_program_luma/chroma + resampler_h_luma/chroma (resample.cpp).
  ResamplingProgram* progHk[2]; // "program, horizontal, kernel": the copy prepared by GetResampler; progH stays unpadded
                                // for the C row and AnalyzeUp2. nullptr: not needed (2x pattern) or shared ([1] -> [0])
  ResizerHFn hresizer[2];       // the resizer kernel GetResampler picked for progHk[p]
  static void AnalyzeUp2(const ResamplingProgram* p, int width, Up2Info& info);

  // fused row path (RGB32, AVX2 / NEON): ring of horizontally upsampled chroma rows, each source row upsampled once
  int ring_rows;      // power of 2, at least the vertical taps + 2
  bool vpairs_ok;     // 8 bit, vertical taps 3..16 in both planes: the vertical pass from interleaved row pairs

  // true if GetFrame takes the fused row path for these CPU flags
  bool UseFusedRows(int cpu) const;

  // horizontal pass of one chroma row (plane p)
  template<typename pixel_t>
  void HRow(pixel_t* d, const pixel_t* s, int p, int cpu) const;

  // the vertical program of plane p
  const ResamplingProgram* ProgV(int field, int p) const { return progV[field][p] ? progV[field][p] : progV[field][0]; }

  // srcX, dst_base, pitches: of the frame or of one field
  template<typename pixel_t>
  void ProcessFusedRows(int field, const BYTE* srcY, const BYTE* srcU, const BYTE* srcV, const BYTE* srcA,
    int pitchY, int pitchUV, int pitchA, BYTE* dst_base, int dst_pitch,
    BYTE* ring, BYTE* pairs, BYTE* a8row, int buf_pitch, int cpu) const;

  template<typename pixel_t>
  void ProcessStrip(int field, int y0, int y1, const BYTE* srcY, const BYTE* srcU, const BYTE* srcV, const BYTE* srcA,
    int pitchY, int pitchUV, int pitchA, BYTE* dst_base, int dst_pitch,
    BYTE* hbuf, BYTE* u444, BYTE* v444, BYTE* rgbp, int buf_pitch, int cpu) const;
};

#endif // __Convert_YUV_To_RGB_Fused_H__
