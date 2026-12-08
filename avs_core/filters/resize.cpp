// Avisynth v2.5.  Copyright 2002 Ben Rudiak-Gould et al.
// http://avisynth.nl

// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program; if not, write to the Free Software
// Foundation, Inc., 675 Mass Ave, Cambridge, MA 02139, USA, or visit
// http://www.gnu.org/copyleft/gpl.html .
//
// Linking Avisynth statically or dynamically with other modules is making a
// combined work based on Avisynth.  Thus, the terms and conditions of the GNU
// General Public License cover the whole combination.
//
// As a special exception, the copyright holders of Avisynth give you
// permission to link Avisynth with independent modules that communicate with
// Avisynth solely through the interfaces defined in avisynth.h, regardless of the license
// terms of these independent modules, and to copy and distribute the
// resulting combined work under terms of your choice, provided that
// every copy of the combined work is accompanied by a complete copy of
// the source code of Avisynth (the version of Avisynth used to produce the
// combined work), being distributed under the terms of the GNU General
// Public License plus this exception.  An independent module is a module
// which is not derived from or based on Avisynth, such as 3rd-party filters,
// import and export plugins, or graphical user interfaces.


#include "resize.h"
#ifdef INTEL_INTRINSICS
#include "intel/resize_sse.h"
#endif
#include "../core/internal.h"
#include "../convert/convert_float16.h"
#include <avs/alignment.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>


/********************************************************************
***** Declare index of new filters for Avisynth's filter engine *****
********************************************************************/

extern const AVSFunction Resize_filters[] = {
  { "VerticalReduceBy2",   BUILTIN_FUNC_PREFIX, "c", VerticalReduceBy2::Create },        // src clip
  { "HorizontalReduceBy2", BUILTIN_FUNC_PREFIX, "c", HorizontalReduceBy2::Create },    // src clip
  { "ReduceBy2",           BUILTIN_FUNC_PREFIX, "c", Create_ReduceBy2 },                         // src clip
  { 0 }
};

template<typename pixel_t>
static void vertical_reduce_c(BYTE* _dstp, const BYTE* _srcp, int _dst_pitch, int _src_pitch, size_t row_size, size_t height) {
  size_t width = row_size / sizeof(pixel_t);
  int dst_pitch = _dst_pitch / sizeof(pixel_t);
  int src_pitch = _src_pitch / sizeof(pixel_t);
  const pixel_t* srcp = reinterpret_cast<const pixel_t*>(_srcp);
  pixel_t* dstp = reinterpret_cast<pixel_t*>(_dstp);

  const pixel_t* srcp_next = srcp + src_pitch;
  const pixel_t* srcp_next2 = srcp + src_pitch * 2;

  pixel_t rounding;
  if (!std::is_floating_point<pixel_t>::value)
    rounding = 2;
  else
    rounding = 0; // float: no rounding

  for (size_t y = 0; y < height - 1; ++y) {
    for (size_t x = 0; x < width; ++x) {
      dstp[x] = (srcp[x] + 2 * srcp_next[x] + srcp_next2[x] + rounding) / 4; // >> 2; /4 float friendly
    }
    dstp += dst_pitch;
    srcp += src_pitch * 2;
    srcp_next += src_pitch * 2;
    srcp_next2 += src_pitch * 2;
  }
  for (size_t x = 0; x < width; ++x) {
    dstp[x] = (srcp[x] + 3 * srcp_next[x] + rounding) / 4; // >> 2; /4 float friendly
  }
}

void vertical_reduce_core(BYTE* dstp, const BYTE* srcp, int dst_pitch, int src_pitch, int row_size, int height, int pixelsize, IScriptEnvironment* env) {
  if (!srcp) {
    return;
  }
#ifdef INTEL_INTRINSICS
  if (pixelsize == 1 && (env->GetCPUFlags() & CPUF_SSE2) && IsPtrAligned(srcp, 16) && row_size >= 16) {
    vertical_reduce_sse2(dstp, srcp, dst_pitch, src_pitch, row_size, height);
  }
  else
#ifdef X86_32
    if (pixelsize == 1 && (env->GetCPUFlags() & CPUF_MMX) && row_size >= 8) {
      vertical_reduce_mmx(dstp, srcp, dst_pitch, src_pitch, row_size, height);
    }
    else
#endif
#endif
      switch (pixelsize) {
      case 1: vertical_reduce_c<uint8_t>(dstp, srcp, dst_pitch, src_pitch, row_size, height); break;
      case 2: vertical_reduce_c<uint16_t>(dstp, srcp, dst_pitch, src_pitch, row_size, height); break;
      default: //case 4:
        vertical_reduce_c<float>(dstp, srcp, dst_pitch, src_pitch, row_size, height); break;
      }

}


/*************************************
 ******* Vertical 2:1 Reduction ******
 ************************************/


VerticalReduceBy2::VerticalReduceBy2(PClip _child, IScriptEnvironment* env)
  : GenericVideoFilter(_child)
{
  const bool hasSubsampledChroma = vi.IsPlanar() && (vi.IsYUV() || vi.IsYUVA()) && (vi.NumComponents() > 1) && !vi.IsYA();

  if (hasSubsampledChroma) {
    const int mod = 2 << vi.GetPlaneHeightSubsampling(PLANAR_U);
    const int mask = mod - 1;
    if (vi.height & mask)
      env->ThrowError("VerticalReduceBy2: Planar source height must be divisible by %d.", mod);
  }

  if (vi.height & 1)
    env->ThrowError("VerticalReduceBy2: Image height must be even");

  original_height = vi.height;
  vi.height >>= 1;

  const int chroma_h_shift = hasSubsampledChroma ? vi.GetPlaneHeightSubsampling(PLANAR_U) : 0;
  if (vi.height < (1 << chroma_h_shift)) {
    env->ThrowError("VerticalReduceBy2: Image too small to be reduced by 2.");
  }
}


static void reduce_frame_half(const VideoInfo& vi, PVideoFrame& src, PVideoFrame& dst, bool doV, bool doH, IScriptEnvironment* env);

PVideoFrame VerticalReduceBy2::GetFrame(int n, IScriptEnvironment* env) {
  PVideoFrame src = child->GetFrame(n, env);
  PVideoFrame dst = env->NewVideoFrameP(vi, &src);
  int pixelsize = vi.ComponentSize();

  if (vi.IsFloat16()) {
    reduce_frame_half(vi, src, dst, true, false, env);
    return dst;
  }

  if (vi.IsPlanar()) {
    int planesYUVA[4] = { PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A };
    int planesYA[2]   = { PLANAR_Y, PLANAR_A }; // no chroma: index 1 is alpha, not U
    int planesRGB[4]  = { PLANAR_G, PLANAR_B, PLANAR_R, PLANAR_A };
    int* planes = vi.IsYA() ? planesYA : (vi.IsYUV() || vi.IsYUVA()) ? planesYUVA : planesRGB;
    for (int p = 0; p < vi.NumComponents(); p++)
    {
      int plane = planes[p];
      vertical_reduce_core(dst->GetWritePtr(plane), src->GetReadPtr(plane), dst->GetPitch(plane), src->GetPitch(plane), dst->GetRowSize(plane), dst->GetHeight(plane), pixelsize, env);
    }
  }
  else {
    int src_pitch = src->GetPitch();
    int dst_pitch = dst->GetPitch();
    int row_size = src->GetRowSize();
    BYTE* dstp = dst->GetWritePtr();
    const BYTE* srcp = src->GetReadPtr();
    vertical_reduce_core(dstp, srcp, dst_pitch, src_pitch, row_size, vi.height, pixelsize, env);
  }
  return dst;
}


/************************************
 **** Horizontal 2:1 Reduction ******
 ***********************************/

HorizontalReduceBy2::HorizontalReduceBy2(PClip _child, IScriptEnvironment* env)
  : GenericVideoFilter(_child)
{
  const bool hasSubsampledChroma = vi.IsPlanar() && (vi.IsYUV() || vi.IsYUVA()) && (vi.NumComponents() > 1) && !vi.IsYA();

  if (hasSubsampledChroma) {
    const int mod = 2 << vi.GetPlaneWidthSubsampling(PLANAR_U);
    const int mask = mod - 1;
    if (vi.width & mask)
      env->ThrowError("HorizontalReduceBy2: Planar source width must be divisible by %d.", mod);
  }

  if (vi.width & 1)
    env->ThrowError("HorizontalReduceBy2: Image width must be even");

  if (vi.IsYUY2() && (vi.width & 3))
    env->ThrowError("HorizontalReduceBy2: YUY2 output image width must be even");

  pixelsize = vi.ComponentSize();
  source_width = vi.width;
  vi.width >>= 1;

  // like VerticalReduceBy2's minimum size guard
  const int chroma_w_shift = hasSubsampledChroma ? vi.GetPlaneWidthSubsampling(PLANAR_U) : 0;
  if (vi.width < (1 << chroma_w_shift)) {
    env->ThrowError("HorizontalReduceBy2: Image too small to be reduced by 2.");
  }
}

// one row: dst_width output samples from 2 * dst_width source samples
template<typename pixel_t>
static AVS_FORCEINLINE void horizontal_reduce_row(pixel_t* dstp, const pixel_t* srcp, int dst_width) {
  pixel_t rounding;
  if (!std::is_floating_point<pixel_t>::value)
    rounding = 1;
  else
    rounding = 0; // float: no rounding

  const int xloops = dst_width - 1;
  for (int x = 0; x < xloops; x++) {
    *dstp = (srcp[0] + 2 * srcp[1] + srcp[2] + rounding * 2) / 4; // >> 2; float-friendly
    dstp++;
    srcp += 2;
  }
  *dstp = (srcp[0] + srcp[1] + rounding) / 2; // >> 1; float-friendly
}

template<typename pixel_t>
static void horizontal_reduce_core(PVideoFrame& dst, PVideoFrame& src, int plane) {
  const BYTE* srcp = src->GetReadPtr(plane);
  BYTE* dstp = dst->GetWritePtr(plane);
  const int src_pitch = src->GetPitch(plane);
  const int dst_pitch = dst->GetPitch(plane);
  const int dst_width = dst->GetRowSize(plane) / sizeof(pixel_t);
  for (int y = 0; y < dst->GetHeight(plane); y++)
    horizontal_reduce_row<pixel_t>(reinterpret_cast<pixel_t*>(dstp + (size_t)y * dst_pitch),
      reinterpret_cast<const pixel_t*>(srcp + (size_t)y * src_pitch), dst_width);
}

// 16 bit float: strips of 16 output rows, the source rows widened to 32 bit float, the 32 bit float code on them
// (vertical, horizontal, or both without rounding between them: ReduceBy2), rounded once: the float32 wrap's result
static void reduce_plane_half(const BYTE* srcp, int src_pitch, int src_width, int src_height, BYTE* dstp, int dst_pitch,
  bool doV, bool doH, IScriptEnvironment* env)
{
  constexpr int strip = 16;
  const int dst_width = doH ? src_width / 2 : src_width;
  const int dst_height = doV ? src_height / 2 : src_height;
  // rows: 2 * strip + 2 source, strip + 1 vertical output, 1 horizontal output
  constexpr int s_row = 0, m_row = 2 * strip + 2, d_row = 3 * strip + 3;
  HalfRows rows(env, src_width, d_row + 1);
  const int fpitch = (int)(rows.stride * sizeof(float));
  for (int y0 = 0; y0 < dst_height; y0 += strip) {
    const int k = std::min(strip, dst_height - y0);
    if (doV) {
      // not the last strip: one more output row (the last row formula, dropped), so the k rows get the formula of
      // the whole plane; its source rows exist below the strip
      const bool last = y0 + k == dst_height;
      const int rows_in = last ? 2 * k : 2 * k + 2;
      for (int i = 0; i < rows_in; i++)
        rows.widen(s_row + i, srcp + (size_t)(2 * y0 + i) * src_pitch, src_width);
      vertical_reduce_c<float>(reinterpret_cast<BYTE*>(rows.row(m_row)), reinterpret_cast<const BYTE*>(rows.row(s_row)),
        fpitch, fpitch, (size_t)src_width * sizeof(float), last ? k : k + 1);
    }
    else {
      for (int i = 0; i < k; i++)
        rows.widen(m_row + i, srcp + (size_t)(y0 + i) * src_pitch, src_width);
    }
    for (int i = 0; i < k; i++) {
      BYTE* d = dstp + (size_t)(y0 + i) * dst_pitch;
      if (doH) {
        horizontal_reduce_row<float>(rows.row(d_row), rows.row(m_row + i), dst_width);
        rows.store(d_row, d, dst_width);
      }
      else
        rows.store(m_row + i, d, dst_width);
    }
  }
}

static void reduce_frame_half(const VideoInfo& vi, PVideoFrame& src, PVideoFrame& dst, bool doV, bool doH, IScriptEnvironment* env)
{
  const int planesYUVA[4] = { PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A };
  const int planesYA[2] = { PLANAR_Y, PLANAR_A };
  const int planesRGB[4] = { PLANAR_G, PLANAR_B, PLANAR_R, PLANAR_A };
  const int* planes = vi.IsYA() ? planesYA : (vi.IsYUV() || vi.IsYUVA()) ? planesYUVA : planesRGB;
  for (int p = 0; p < vi.NumComponents(); p++) {
    const int plane = planes[p];
    reduce_plane_half(src->GetReadPtr(plane), src->GetPitch(plane), src->GetRowSize(plane) / 2, src->GetHeight(plane),
      dst->GetWritePtr(plane), dst->GetPitch(plane), doV, doH, env);
  }
}

PVideoFrame HorizontalReduceBy2::GetFrame(int n, IScriptEnvironment* env)
{
  if (vi.IsFloat16()) {
    PVideoFrame src = (fused_source ? fused_source : child)->GetFrame(n, env);
    PVideoFrame dst = env->NewVideoFrameP(vi, &src);
    reduce_frame_half(vi, src, dst, !!fused_source, true, env);
    return dst;
  }

  PVideoFrame src = child->GetFrame(n, env);
  PVideoFrame dst = env->NewVideoFrameP(vi, &src);
  if (vi.IsPlanar()) {

    int planesYUVA[4] = { PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A };
    int planesYA[2]   = { PLANAR_Y, PLANAR_A }; // no chroma: index 1 is alpha, not U
    int planesRGB[4]  = { PLANAR_G, PLANAR_B, PLANAR_R, PLANAR_A };
    int* planes = vi.IsYA() ? planesYA : (vi.IsYUV() || vi.IsYUVA()) ? planesYUVA : planesRGB;
    for (int p = 0; p < vi.NumComponents(); p++)
    {
      int plane = planes[p];
      switch (pixelsize) {
      case 1: horizontal_reduce_core<uint8_t>(dst, src, plane); break;
      case 2: horizontal_reduce_core<uint16_t>(dst, src, plane); break;
      default: // case 4:
        horizontal_reduce_core<float>(dst, src, plane); break;
      }
    }
    return dst;
  }

  int src_gap = src->GetPitch() - src->GetRowSize();  //aka 'modulo' in VDub filter terminology
  int dst_gap = dst->GetPitch() - dst->GetRowSize();

  BYTE* dstp = dst->GetWritePtr();

  if (vi.IsYUY2() && (!(vi.width & 1))) {

    const BYTE* srcp = src->GetReadPtr();
    for (int y = vi.height; y > 0; --y) {
      for (int x = (vi.width >> 1) - 1; x; --x) {
        dstp[0] = (srcp[0] + 2 * srcp[2] + srcp[4] + 2) >> 2;
        dstp[1] = (srcp[1] + 2 * srcp[5] + srcp[9] + 2) >> 2;
        dstp[2] = (srcp[4] + 2 * srcp[6] + srcp[8] + 2) >> 2;
        dstp[3] = (srcp[3] + 2 * srcp[7] + srcp[11] + 2) >> 2;
        dstp += 4;
        srcp += 8;
      }
      dstp[0] = (srcp[0] + 2 * srcp[2] + srcp[4] + 2) >> 2;
      dstp[1] = (srcp[1] + srcp[5] + 1) >> 1;
      dstp[2] = (srcp[4] + srcp[6] + 1) >> 1;
      dstp[3] = (srcp[3] + srcp[7] + 1) >> 1;
      dstp += dst_gap + 4;
      srcp += src_gap + 8;

    }
  }
  else if (vi.IsRGB24() || vi.IsRGB48()) {
    const BYTE* srcp = src->GetReadPtr();
    if (pixelsize == 1) {
      for (int y = vi.height; y > 0; --y) {
        for (int x = (source_width - 1) >> 1; x; --x) {
          dstp[0] = (srcp[0] + 2 * srcp[3] + srcp[6] + 2) >> 2;
          dstp[1] = (srcp[1] + 2 * srcp[4] + srcp[7] + 2) >> 2;
          dstp[2] = (srcp[2] + 2 * srcp[5] + srcp[8] + 2) >> 2;
          dstp += 3;
          srcp += 6;
        }
        if (source_width & 1) {
          dstp += dst_gap;
          srcp += src_gap + 3;
        }
        else {
          dstp[0] = (srcp[0] + srcp[3] + 1) >> 1;
          dstp[1] = (srcp[1] + srcp[4] + 1) >> 1;
          dstp[2] = (srcp[2] + srcp[5] + 1) >> 1;
          dstp += dst_gap + 3;
          srcp += src_gap + 6;
        }
      }
    }
    else { // pixelsize==2 RGB48
      uint16_t* dstp16 = reinterpret_cast<uint16_t*>(dstp);
      const uint16_t* srcp16 = reinterpret_cast<const uint16_t*>(srcp);
      dst_gap /= sizeof(uint16_t);
      src_gap /= sizeof(uint16_t);
      for (int y = vi.height; y > 0; --y) {
        for (int x = (source_width - 1) >> 1; x; --x) {
          dstp16[0] = (srcp16[0] + 2 * srcp16[3] + srcp16[6] + 2) >> 2;
          dstp16[1] = (srcp16[1] + 2 * srcp16[4] + srcp16[7] + 2) >> 2;
          dstp16[2] = (srcp16[2] + 2 * srcp16[5] + srcp16[8] + 2) >> 2;
          dstp16 += 3;
          srcp16 += 6;
        }
        if (source_width & 1) {
          dstp16 += dst_gap;
          srcp16 += src_gap + 3;
        }
        else {
          dstp16[0] = (srcp16[0] + srcp16[3] + 1) >> 1;
          dstp16[1] = (srcp16[1] + srcp16[4] + 1) >> 1;
          dstp16[2] = (srcp16[2] + srcp16[5] + 1) >> 1;
          dstp16 += dst_gap + 3;
          srcp16 += src_gap + 6;
        }
      }
    }
  }
  else if (vi.IsRGB32() || vi.IsRGB64()) {  //rgb32
    const BYTE* srcp = src->GetReadPtr();
    if (pixelsize == 1) {
      for (int y = vi.height; y > 0; --y) {
        for (int x = (source_width - 1) >> 1; x; --x) {
          dstp[0] = (srcp[0] + 2 * srcp[4] + srcp[8] + 2) >> 2;
          dstp[1] = (srcp[1] + 2 * srcp[5] + srcp[9] + 2) >> 2;
          dstp[2] = (srcp[2] + 2 * srcp[6] + srcp[10] + 2) >> 2;
          dstp[3] = (srcp[3] + 2 * srcp[7] + srcp[11] + 2) >> 2;
          dstp += 4;
          srcp += 8;
        }
        if (source_width & 1) {
          dstp += dst_gap;
          srcp += src_gap + 4;
        }
        else {
          dstp[0] = (srcp[0] + srcp[4] + 1) >> 1;
          dstp[1] = (srcp[1] + srcp[5] + 1) >> 1;
          dstp[2] = (srcp[2] + srcp[6] + 1) >> 1;
          dstp[3] = (srcp[3] + srcp[7] + 1) >> 1;
          dstp += dst_gap + 4;
          srcp += src_gap + 8;
        }
      }
    }
    else { // pixelsize==2 rgb64
      uint16_t* dstp16 = reinterpret_cast<uint16_t*>(dstp);
      const uint16_t* srcp16 = reinterpret_cast<const uint16_t*>(srcp);
      dst_gap /= sizeof(uint16_t);
      src_gap /= sizeof(uint16_t);
      for (int y = vi.height; y > 0; --y) {
        for (int x = (source_width - 1) >> 1; x; --x) {
          dstp16[0] = (srcp16[0] + 2 * srcp16[4] + srcp16[8] + 2) >> 2;
          dstp16[1] = (srcp16[1] + 2 * srcp16[5] + srcp16[9] + 2) >> 2;
          dstp16[2] = (srcp16[2] + 2 * srcp16[6] + srcp16[10] + 2) >> 2;
          dstp16[3] = (srcp16[3] + 2 * srcp16[7] + srcp16[11] + 2) >> 2;
          dstp16 += 4;
          srcp16 += 8;
        }
        if (source_width & 1) {
          dstp16 += dst_gap;
          srcp16 += src_gap + 4;
        }
        else {
          dstp16[0] = (srcp16[0] + srcp16[4] + 1) >> 1;
          dstp16[1] = (srcp16[1] + srcp16[5] + 1) >> 1;
          dstp16[2] = (srcp16[2] + srcp16[6] + 1) >> 1;
          dstp16[3] = (srcp16[3] + srcp16[7] + 1) >> 1;
          dstp16 += dst_gap + 4;
          srcp16 += src_gap + 8;
        }
      }
    }
  }
  return dst;
}

/**************************************
 *****  ReduceBy2 Factory Method  *****
 *************************************/


AVSValue __cdecl Create_ReduceBy2(AVSValue args, void*, IScriptEnvironment* env)
{
  PClip clip = args[0].AsClip();
  if (clip->GetVideoInfo().IsFloat16()) {
    HorizontalReduceBy2* h = new HorizontalReduceBy2(new VerticalReduceBy2(clip, env), env);
    h->FuseVertical(clip);
    return h;
  }
  return new HorizontalReduceBy2(new VerticalReduceBy2(clip, env), env);
}



