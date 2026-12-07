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


// Avisynth filter:  Swap planes
// by Klaus Post
// adapted by Richard Berg (avisynth-dev@richardberg.net)
// iSSE code by Ian Brabham

#include <avs/config.h>
#ifdef AVS_WINDOWS
#include <avs/win.h>
#else
#include <avs/posix.h>
#endif
#include "planeswap.h"
#ifdef INTEL_INTRINSICS
#include "intel/planeswap_sse.h"
#include "intel/planeswap_avx2.h"
#endif
#ifdef NEON_INTRINSICS
#include "aarch64/planeswap_neon.h"
#endif
#include "../core/internal.h"
#include "../core/float16.h"
#include "../core/strings.h"
#include <algorithm>

// the same sample format: the bit depth and, at 16 bits, integer or 16 bit float
static bool SameSampleFormat(const VideoInfo& a, const VideoInfo& b)
{
  return a.BitsPerComponent() == b.BitsPerComponent() && a.IsFloat16() == b.IsFloat16();
}
#include <avs/alignment.h>
#include "../convert/convert_planar.h"
#include "../convert/convert_rgb.h"
#include "../convert/convert.h"
#include "../convert/convert_helper.h"
#include "stdint.h"


/********************************************************************
***** Declare index of new filters for Avisynth's filter engine *****
********************************************************************/

extern const AVSFunction Swap_filters[] = {
  {  "SwapUV", BUILTIN_FUNC_PREFIX, "c", SwapUV::CreateSwapUV },
  {  "UToY",   BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateUToY },
  {  "VToY",   BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateVToY },
  {  "UToY8",  BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateUToY8 },
  {  "VToY8",  BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateVToY8 },
  {  "ExtractY",  BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateYToY8 }, // differs, YUY2 checks inside
  {  "ExtractU",  BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateUToY8 }, // differs, YUY2 checks inside
  {  "ExtractV",  BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateVToY8 }, // differs, YUY2 checks inside
  {  "ExtractA",  BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateAnyToY8, (void *)SwapUVToY::AToY8 },
  {  "ExtractR",  BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateAnyToY8, (void *)SwapUVToY::RToY8 },
  {  "ExtractG",  BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateAnyToY8, (void *)SwapUVToY::GToY8 },
  {  "ExtractB",  BUILTIN_FUNC_PREFIX, "c", SwapUVToY::CreateAnyToY8, (void *)SwapUVToY::BToY8 },
  {  "YToUV",  BUILTIN_FUNC_PREFIX, "cc", SwapYToUV::CreateYToUV },
  {  "YToUV",  BUILTIN_FUNC_PREFIX, "ccc", SwapYToUV::CreateYToYUV },
  {  "YToUV",  BUILTIN_FUNC_PREFIX, "cccc", SwapYToUV::CreateYToYUVA }, // avs+ alpha planes
  {  "PlaneToY",  BUILTIN_FUNC_PREFIX, "c[plane]s", SwapUVToY::CreatePlaneToY8 },
  {  "CombinePlanes",  BUILTIN_FUNC_PREFIX, "c[planes]s[source_planes]s[pixel_type]s[sample_clip]c", CombinePlanes::CreateCombinePlanes, (void *)1},
  {  "CombinePlanes",  BUILTIN_FUNC_PREFIX, "cc[planes]s[source_planes]s[pixel_type]s[sample_clip]c", CombinePlanes::CreateCombinePlanes, (void *)2},
  {  "CombinePlanes",  BUILTIN_FUNC_PREFIX, "ccc[planes]s[source_planes]s[pixel_type]s[sample_clip]c", CombinePlanes::CreateCombinePlanes, (void *)3},
  {  "CombinePlanes",  BUILTIN_FUNC_PREFIX, "cccc[planes]s[source_planes]s[pixel_type]s[sample_clip]c", CombinePlanes::CreateCombinePlanes, (void *)4},
  { 0 }
};


/**************************************
 *  Swap - swaps UV on planar maps
 **************************************/

static void yuy2_swap_c(const BYTE* srcp, BYTE* dstp, int src_pitch, int dst_pitch, int width, int height)
{
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; x += 4) {
      dstp[x + 0] = srcp[x + 0];
      dstp[x + 3] = srcp[x + 1];
      dstp[x + 2] = srcp[x + 2];
      dstp[x + 1] = srcp[x + 3];
    }
    srcp += src_pitch;
    dstp += dst_pitch;
  }
}

AVSValue __cdecl SwapUV::CreateSwapUV(AVSValue args, void* , IScriptEnvironment* env)
{
  PClip p = args[0].AsClip();
  if (p->GetVideoInfo().IsY() || p->GetVideoInfo().IsYA())
    return p;
  if (p->GetVideoInfo().NumComponents() == 1) // only RAW_32 left, old code worked like this
    return p;
  return new SwapUV(p, env);
}


SwapUV::SwapUV(PClip _child, IScriptEnvironment* env) : GenericVideoFilter(_child)
{
  if (!vi.IsYUV() && !vi.IsYUVA())
    env->ThrowError("SwapUV: Y, YA, YUV or YUVA data only!");
}

PVideoFrame __stdcall SwapUV::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame src = child->GetFrame(n, env);

  if (vi.IsPlanar()) {
    // Abuse subframe to flip the UV plane pointers -- extremely fast but a bit naughty!
    // !! if offsets would be size_t, be cautious when you subtract two unsigned size_t variables
    const int uvoffset = src->GetOffset(PLANAR_V) - src->GetOffset(PLANAR_U); // very naughty - don't do this at home!!
    if (vi.NumComponents() == 4) {
      return env->SubframePlanarA(src, 0, src->GetPitch(PLANAR_Y), src->GetRowSize(PLANAR_Y), src->GetHeight(PLANAR_Y),
        uvoffset, -uvoffset, src->GetPitch(PLANAR_V), 0);
    }
    else {
      return env->SubframePlanar(src, 0, src->GetPitch(PLANAR_Y), src->GetRowSize(PLANAR_Y), src->GetHeight(PLANAR_Y),
        uvoffset, -uvoffset, src->GetPitch(PLANAR_V));
    }
  }

  // YUY2
  PVideoFrame dst = env->NewVideoFrameP(vi, &src);
  const BYTE* srcp = src->GetReadPtr();
  BYTE* dstp = dst->GetWritePtr();
  int src_pitch = src->GetPitch();
  int dst_pitch = dst->GetPitch();
  int rowsize = src->GetRowSize();
#ifdef INTEL_INTRINSICS
  if ((env->GetCPUFlags() & CPUF_SSSE3))
    yuy2_swap_ssse3(srcp, dstp, src_pitch, dst_pitch, rowsize, vi.height);
  else if ((env->GetCPUFlags() & CPUF_SSE2))
    yuy2_swap_sse2(srcp, dstp, src_pitch, dst_pitch, rowsize, vi.height);
#ifdef X86_32
  else if (env->GetCPUFlags() & CPUF_INTEGER_SSE) // need pshufw
    yuy2_swap_isse(srcp, dstp, src_pitch, dst_pitch, rowsize, vi.height);
#endif
  else
#endif
{
  yuy2_swap_c(srcp, dstp, src_pitch, dst_pitch, rowsize, vi.height);
}
  return dst;
}


AVSValue __cdecl SwapUVToY::CreateUToY(AVSValue args, void* , IScriptEnvironment* env)
{
  return new SwapUVToY(args[0].AsClip(), UToY, env);
}

AVSValue __cdecl SwapUVToY::CreateUToY8(AVSValue args, void* , IScriptEnvironment* env)
{
  PClip clip = args[0].AsClip();
  return new SwapUVToY(clip, (clip->GetVideoInfo().IsYUY2()) ? YUY2UToY8 : UToY8, env);
}

AVSValue __cdecl SwapUVToY::CreateYToY8(AVSValue args, void* , IScriptEnvironment* env)
{
  PClip clip = args[0].AsClip();
  if(clip->GetVideoInfo().IsYUY2())
    return new ConvertYUY2ToYV16_or_Y(clip, true /*to_y*/, env);
  else
    return new SwapUVToY(clip, YToY8, env);
}

AVSValue __cdecl SwapUVToY::CreateVToY(AVSValue args, void* , IScriptEnvironment* env)
{
  return new SwapUVToY(args[0].AsClip(), VToY, env);
}

AVSValue __cdecl SwapUVToY::CreateVToY8(AVSValue args, void* , IScriptEnvironment* env)
{
  PClip clip = args[0].AsClip();
  return new SwapUVToY(clip, (clip->GetVideoInfo().IsYUY2()) ? YUY2VToY8 : VToY8, env);
}

AVSValue __cdecl SwapUVToY::CreateAnyToY8(AVSValue args, void* user_data, IScriptEnvironment* env)
{
  int mode = (int)(intptr_t)(user_data);
  PClip clip = args[0].AsClip();

  // Packed RGB (RGB24/32/48/64): pass directly to SwapUVToY; GetFrame handles
  // channel extraction with correct bottom-up row order.  No planar conversion needed.

  if(clip->GetVideoInfo().IsYUY2() && mode == YToY8)
    return new ConvertYUY2ToYV16_or_Y(clip, true /*to_y*/, env);

  if (clip->GetVideoInfo().IsY() && mode == YToY8)
    return clip;

  return new SwapUVToY(clip, mode, env);
}

AVSValue __cdecl SwapUVToY::CreatePlaneToY8(AVSValue args, void* , IScriptEnvironment* env) {
    PClip clip = args[0].AsClip();

    const VideoInfo& vi_input = clip->GetVideoInfo();

    const char* plane = args[1].AsString("");
    int mode = 0;
    // enum {UToY=1, VToY, UToY8, VToY8, YUY2UToY8, YUY2VToY8, AToY8, RToY8, GToY8, BToY8, YToY8};
    if (!lstrcmpi(plane, "Y")) mode = YToY8;
    else if (!lstrcmpi(plane, "U")) mode = vi_input.IsYUY2() ? YUY2UToY8 : UToY8;
    else if (!lstrcmpi(plane, "V")) mode = vi_input.IsYUY2() ? YUY2VToY8 : VToY8;
    else if (!lstrcmpi(plane, "A")) mode = AToY8;
    else if (!lstrcmpi(plane, "R")) mode = RToY8;
    else if (!lstrcmpi(plane, "G")) mode = GToY8;
    else if (!lstrcmpi(plane, "B")) mode = BToY8;
    else env->ThrowError("PlaneToY: Invalid plane!");

    return CreateAnyToY8(args, (void* )(intptr_t)mode, env);
}


SwapUVToY::SwapUVToY(PClip _child, int _mode, IScriptEnvironment* env)
  : GenericVideoFilter(_child), mode(_mode)
{
  bool YUVmode = mode == YToY8 || mode == UToY8 || mode == VToY8 || mode == UToY || mode == VToY || mode == YUY2UToY8 || mode == YUY2VToY8;
  bool RGBmode = mode == RToY8 || mode == GToY8 || mode == BToY8;
  bool Alphamode = mode == AToY8;

  // RGB32/64 are packed RGBA; RGB24/48 have no alpha channel.
  if(!vi.IsYUVA() && !vi.IsPlanarRGBA() && !(vi.IsRGB32() || vi.IsRGB64()) && Alphamode)
      env->ThrowError("PlaneToY: Clip has no Alpha channel!");

  if (!vi.IsYUV() && !vi.IsYUVA() && YUVmode )
    env->ThrowError("PlaneToY: clip is not Y, YA, YUV or YUVA!");

  // IsRGB() covers both packed (RGB24/32/48/64) and planar RGB/RGBA.
  if (!vi.IsRGB() && RGBmode)
      env->ThrowError("PlaneToY: clip is not RGB!");

  if (vi.NumComponents() == 1 && mode != YToY8)
    env->ThrowError("PlaneToY: channel cannot be extracted from a greyscale clip!");

  // YA: only Y and A are valid
  if (vi.IsYA() && mode != YToY8 && mode != AToY8)
    env->ThrowError("PlaneToY: channel cannot be extracted from a YA clip!");

  if(YUVmode && (mode!=YToY8)){
    vi.height >>= vi.GetPlaneHeightSubsampling(PLANAR_U);
    vi.width  >>= vi.GetPlaneWidthSubsampling(PLANAR_U);
  }

  if (mode == YToY8 || mode == UToY8 || mode == VToY8 || mode == YUY2UToY8 || mode == YUY2VToY8 || RGBmode || Alphamode)
  {
    // although the name is Y8, greyscale keeps the source's sample format (bit depth, 16 bit float too):
    // CS_Y8, Y10..Y16, Y32, YH
    vi.pixel_type = VideoInfo::CS_GENERIC_Y | (vi.pixel_type & VideoInfo::CS_Sample_Bits_Mask);
  }
}

PVideoFrame __stdcall SwapUVToY::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame src = child->GetFrame(n, env);
  const VideoInfo& src_vi = child->GetVideoInfo();

  // -----------------------------------------------------------------------
  // Packed RGB (RGB24/32/48/64) channel extraction.
  // Packed RGB is stored bottom-up; the Subframe offset trick used for
  // planar formats does not apply here.  We iterate rows in reverse order
  // from the source while writing top-down into the Y-only destination.
  // -----------------------------------------------------------------------
  if (src_vi.IsRGB() && !src_vi.IsPlanarRGB() && !src_vi.IsPlanarRGBA()) {
    PVideoFrame dst = env->NewVideoFrameP(vi, &src);
    const int height = vi.height;
    const int width  = vi.width;
    const int pixelsize      = src_vi.ComponentSize();   // 1 (8-bit) or 2 (16-bit)
    const int src_components = src_vi.NumComponents();   // 3 (RGB24/48) or 4 (RGB32/64)

    // Byte offset of the requested channel within one packed pixel.
    // Memory order: B=0, G=1, R=2, A=3 (each occupies pixelsize bytes).
    int channel_index;
    switch (mode) {
    case BToY8: channel_index = 0; break;
    case GToY8: channel_index = 1; break;
    case RToY8: channel_index = 2; break;
    default /*AToY8*/: channel_index = 3; break;
    }
    const int byte_offset   = channel_index * pixelsize;
    const int pixel_stride  = src_components * pixelsize; // bytes between adjacent pixels

    const BYTE* srcp_bottom = src->GetReadPtr()
                              + static_cast<ptrdiff_t>(src->GetPitch()) * (height - 1);
    const int src_pitch  = src->GetPitch();
    BYTE*     dstp_base  = dst->GetWritePtr();
    const int dst_pitch  = dst->GetPitch();

#ifdef INTEL_INTRINSICS
    const bool avx2 = (env->GetCPUFlags() & CPUF_AVX2) != 0;
    const bool sse2 = (env->GetCPUFlags() & CPUF_SSE2) != 0;
    const bool ssse3 = (env->GetCPUFlags() & CPUF_SSSE3) != 0;
    if (avx2 && (src_vi.IsRGB32() || src_vi.IsRGB64())) {
      if (src_vi.IsRGB32()) {
        switch (channel_index) {
        case 0: extract_packed_rgb32_channel_avx2<0>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 1: extract_packed_rgb32_channel_avx2<1>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 2: extract_packed_rgb32_channel_avx2<2>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 3: extract_packed_rgb32_channel_avx2<3>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        }
      } else { // RGB64
        switch (channel_index) {
        case 0: extract_packed_rgb64_channel_avx2<0>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 1: extract_packed_rgb64_channel_avx2<1>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 2: extract_packed_rgb64_channel_avx2<2>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 3: extract_packed_rgb64_channel_avx2<3>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        }
      }
    } else if (avx2 && src_vi.IsRGB24() && channel_index <= 2 && width >= 32) {
      // RGB24 AVX2: 32 pixels/iter; needs width >= 32 for the overlap-remainder to be valid.
      switch (channel_index) {
      case 0: extract_packed_rgb_noalpha_channel_avx2<uint8_t, 0>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      case 1: extract_packed_rgb_noalpha_channel_avx2<uint8_t, 1>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      case 2: extract_packed_rgb_noalpha_channel_avx2<uint8_t, 2>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      }
    } else if (avx2 && src_vi.IsRGB48() && channel_index <= 2 && width >= 16) {
      // RGB48 AVX2: 16 pixels/iter; needs width >= 16 for the overlap-remainder to be valid.
      switch (channel_index) {
      case 0: extract_packed_rgb_noalpha_channel_avx2<uint16_t, 0>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      case 1: extract_packed_rgb_noalpha_channel_avx2<uint16_t, 1>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      case 2: extract_packed_rgb_noalpha_channel_avx2<uint16_t, 2>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      }
    } else if (ssse3 && src_vi.IsRGB24() && channel_index <= 2 && width >= 16) {
      // RGB24 SSSE3: 16 pixels/iter (no pshufb in plain SSE2: SSE2-only CPUs use C)
      switch (channel_index) {
      case 0: extract_packed_rgb_noalpha_channel_ssse3<uint8_t, 0>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      case 1: extract_packed_rgb_noalpha_channel_ssse3<uint8_t, 1>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      case 2: extract_packed_rgb_noalpha_channel_ssse3<uint8_t, 2>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      }
    } else if (ssse3 && src_vi.IsRGB48() && channel_index <= 2 && width >= 8) {
      // RGB48 SSSE3: 8 pixels/iter
      switch (channel_index) {
      case 0: extract_packed_rgb_noalpha_channel_ssse3<uint16_t, 0>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      case 1: extract_packed_rgb_noalpha_channel_ssse3<uint16_t, 1>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      case 2: extract_packed_rgb_noalpha_channel_ssse3<uint16_t, 2>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
      }
    } else if (sse2 && (src_vi.IsRGB32() || src_vi.IsRGB64())) {
      if (src_vi.IsRGB32()) {
        switch (channel_index) {
        case 0: extract_packed_rgb32_channel_sse2<0>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 1: extract_packed_rgb32_channel_sse2<1>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 2: extract_packed_rgb32_channel_sse2<2>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 3: extract_packed_rgb32_channel_sse2<3>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        }
      } else { // RGB64
        switch (channel_index) {
        case 0: extract_packed_rgb64_channel_sse2<0>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 1: extract_packed_rgb64_channel_sse2<1>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 2: extract_packed_rgb64_channel_sse2<2>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        case 3: extract_packed_rgb64_channel_sse2<3>(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height); break;
        }
      }
    } else
#endif
#ifdef NEON_INTRINSICS
    if (env->GetCPUFlags() & CPUF_ARM_NEON) {
      extract_packed_rgb_channel_neon(srcp_bottom, dstp_base, src_pitch, dst_pitch, width, height, pixelsize, src_components, channel_index);
    } else
#endif
    { // C fallback (RGB24/48 without SSSE3, RGB32/64 without SSE2, or small widths)
      const BYTE* srcp = srcp_bottom + byte_offset;
      BYTE*       dstp = dstp_base;
      if (pixelsize == 1) {
        for (int y = 0; y < height; ++y) {
          for (int x = 0; x < width; ++x)
            dstp[x] = srcp[x * pixel_stride];
          srcp -= src_pitch;
          dstp += dst_pitch;
        }
      } else { // pixelsize == 2 (RGB48 / RGB64)
        for (int y = 0; y < height; ++y) {
          uint16_t* dstp16 = reinterpret_cast<uint16_t*>(dstp);
          for (int x = 0; x < width; ++x)
            dstp16[x] = *reinterpret_cast<const uint16_t*>(srcp + x * pixel_stride);
          srcp -= src_pitch;
          dstp += dst_pitch;
        }
      }
    }

    auto props = env->getFramePropsRW(dst);
    env->propDeleteKey(props, "_ChromaLocation");
    if (mode == AToY8)
      env->propSetInt(props, "_Range", ColorRange_e::AVS_RANGE_FULL, AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
    return dst;
  }

  bool NonYUY2orPackedRGBtoY8 = true;
  int target_plane, source_plane;
  switch (mode) {
  case YToY8: source_plane = PLANAR_Y; target_plane = PLANAR_Y; break;
  case UToY8: source_plane = PLANAR_U; target_plane = PLANAR_Y; break;
  case VToY8: source_plane = PLANAR_V; target_plane = PLANAR_Y; break;
  case RToY8: source_plane = PLANAR_R; target_plane = PLANAR_G; break; // Planar RGB: GBR!
  case GToY8: source_plane = PLANAR_G; target_plane = PLANAR_G; break;
  case BToY8: source_plane = PLANAR_B; target_plane = PLANAR_G; break;
  case AToY8: source_plane = PLANAR_A; target_plane = vi.IsYUVA() ? PLANAR_Y : PLANAR_G; break; // Planar RGB: GBR!
  default: NonYUY2orPackedRGBtoY8 = false;
  }
  if (NonYUY2orPackedRGBtoY8) {
    // !! if offsets would be size_t, be cautious when you subtract two unsigned size_t variables
    const int offset = src->GetOffset(source_plane) - src->GetOffset(target_plane); // very naughty - don't do this at home!!
                                                                                    // Abuse Subframe to snatch the U/V/R/G/B/A plane
    PVideoFrame sub = env->Subframe(src, offset, src->GetPitch(source_plane), src->GetRowSize(source_plane), src->GetHeight(source_plane));
    // We have a single plane. It's safe to mod props after a subframe.
    // Remove props that are irrelevant to a single plane.
    // _ChromaLocation, (_Primaries, _Transfer)
    auto props = env->getFramePropsRW(sub);
    env->propDeleteKey(props, "_ChromaLocation");
    // keep _Matrix (?) fixme: really?
    if (mode == AToY8) // alpha is always full range, otherwise keep source
      env->propSetInt(props, "_Range", ColorRange_e::AVS_RANGE_FULL, AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
    // else we keep _Range value (if any)
    return sub;
  }

  PVideoFrame dst = env->NewVideoFrameP(vi, &src);
  if (mode == YUY2UToY8 || mode == YUY2VToY8 || vi.IsYUY2()) {
    const BYTE* srcp = src->GetReadPtr();
    BYTE* dstp = dst->GetWritePtr();
    int src_pitch = src->GetPitch();
    int dst_pitch = dst->GetPitch();
    int pos = (mode == YUY2UToY8 || mode == UToY) ? 1 : 3; // YUYV U=offset#1 V=offset#3

    if (vi.IsYUY2()) {  // YUY2 to YUY2
      int rowsize = dst->GetRowSize();
#ifdef INTEL_INTRINSICS
      if (env->GetCPUFlags() & CPUF_SSE2) {
        yuy2_uvtoy_sse2(srcp, dstp, src_pitch, dst_pitch, rowsize, vi.height, pos);
        return dst;
      }
#endif

      srcp += pos;
      for (int y = 0; y < vi.height; ++y) {
        for (int x = 0; x < rowsize; x += 2) {
          dstp[x + 0] = srcp[2 * x];
          dstp[x + 1] = 0x80;
        }
        srcp += src_pitch;
        dstp += dst_pitch;
      }
      return dst;
    }

    // YUY2 to Y8

    auto props = env->getFramePropsRW(dst);
    env->propDeleteKey(props, "_ChromaLocation");

#ifdef INTEL_INTRINSICS
    if (env->GetCPUFlags() & CPUF_SSE2) {
      yuy2_uvtoy8_sse2(srcp, dstp, src_pitch, dst_pitch, vi.width, vi.height, pos);
      return dst;
    }
#endif
    srcp += pos;
    for (int y = 0; y < vi.height; ++y) {
      for (int x = 0; x < vi.width; ++x) {
        dstp[x] = srcp[x * 4];
      }
      srcp += src_pitch;
      dstp += dst_pitch;
    }
    return dst;
  }

  // Planar to Planar. Only two modes possible UToY and VToY
  // Copy U or V to Y and set the other chroma planes to grey
  const int plane = mode == UToY ? PLANAR_U : PLANAR_V;
  env->BitBlt(dst->GetWritePtr(PLANAR_Y), dst->GetPitch(PLANAR_Y), src->GetReadPtr(plane),
    src->GetPitch(plane), src->GetRowSize(plane), src->GetHeight(plane));

  // Clear chroma
  int pitch = dst->GetPitch(PLANAR_U);
  int height = dst->GetHeight(PLANAR_U);
  int rowsize = dst->GetRowSize(PLANAR_U);
  BYTE* dstp_u = dst->GetWritePtr(PLANAR_U);
  BYTE* dstp_v = dst->GetWritePtr(PLANAR_V);

  if (vi.ComponentSize() == 1) {  // 8bit
    fill_chroma<BYTE>(dstp_u, dstp_v, height, rowsize, pitch, 0x80);
  }
  else if (vi.IsFloat16()) { // 16 bit float: as 32 bit float, rounded
    fill_chroma<uint16_t>(dstp_u, dstp_v, height, rowsize, pitch, float_to_half(uv8tof(128)));
  }
  else if (vi.ComponentSize() == 2) {  // 16bit
    uint16_t grey_val = 1 << (vi.BitsPerComponent() - 1); // 0x8000 for 16 bit
    fill_chroma<uint16_t>(dstp_u, dstp_v, height, rowsize, pitch, grey_val);
  }
  else {  // 32bit(float)
    float grey_val = uv8tof(128);
    fill_chroma<float>(dstp_u, dstp_v, height, rowsize, pitch, grey_val);
  }

  // Output size follows chroma: source alpha may not fit, always opaque
  if (vi.IsYUVA()) {
    BYTE* dstp_a = dst->GetWritePtr(PLANAR_A);
    const int pitch_a = dst->GetPitch(PLANAR_A);
    const int height_a = dst->GetHeight(PLANAR_A);
    const int rowsize_a = dst->GetRowSize(PLANAR_A);
    if (vi.ComponentSize() == 1)
      fill_plane<BYTE>(dstp_a, height_a, rowsize_a, pitch_a, 255);
    else if (vi.IsFloat16())
      fill_plane<uint16_t>(dstp_a, height_a, rowsize_a, pitch_a, float_to_half(1.0f));
    else if (vi.ComponentSize() == 2)
      fill_plane<uint16_t>(dstp_a, height_a, rowsize_a, pitch_a, (uint16_t)((1 << vi.BitsPerComponent()) - 1));
    else
      fill_plane<float>(dstp_a, height_a, rowsize_a, pitch_a, 1.0f);
  }

  return dst;
}


AVSValue __cdecl SwapYToUV::CreateYToUV(AVSValue args, void* , IScriptEnvironment* env)
{
  return new SwapYToUV(args[0].AsClip(), args[1].AsClip(), NULL , NULL, env);
}

AVSValue __cdecl SwapYToUV::CreateYToYUV(AVSValue args, void* , IScriptEnvironment* env)
{
  return new SwapYToUV(args[0].AsClip(), args[1].AsClip(), args[2].AsClip(), NULL, env);
}

AVSValue __cdecl SwapYToUV::CreateYToYUVA(AVSValue args, void* , IScriptEnvironment* env)
{
  return new SwapYToUV(args[0].AsClip(), args[1].AsClip(), args[2].AsClip(), args[3].AsClip(), env);
}

SwapYToUV::SwapYToUV(PClip _child, PClip _clip, PClip _clipY, PClip _clipA, IScriptEnvironment* env)
  : GenericVideoFilter(_child), clip(_clip), clipY(_clipY), clipA(_clipA)
{
  // with alpha clip: clipU must be Y, YA or YUVA (IsYUVA includes YA); YUV and YUY2 are rejected
  if(!(vi.IsYUVA() || vi.IsY()) && clipA)
    env->ThrowError("YToUV: Only Y, YA or YUVA data accepted when alpha clip is provided");
  // IsYUV includes Y and YUY2, IsYUVA includes YA: rejects RGB only
  if (!vi.IsYUV() && !vi.IsYUVA())
  {
    env->ThrowError("YToUV: Only Y, YA, YUV or YUVA data accepted");
  }

  // The planes are copied as they are, so a source with other sample storage would not fit the output frame
  const VideoInfo& vi2 = clip->GetVideoInfo();
  if (!vi2.IsYUV() && !vi2.IsYUVA())
    env->ThrowError("YToUV: V clip: only Y, YA, YUV or YUVA data accepted");
  if (!SameSampleFormat(vi, vi2))
    env->ThrowError("YToUV: different U and V clip bit depth");
  if (vi.height != vi2.height)
    env->ThrowError("YToUV: Clips do not have the same height (U & V mismatch) !");
  if (vi.width != vi2.width)
    env->ThrowError("YToUV: Clips do not have the same width (U & V mismatch) !");
  if (vi.IsYUY2() != vi2.IsYUY2())
    env->ThrowError("YToUV: YUY2 Clips must have same colorspace (U & V mismatch) !");

  // no third parameter: no Y clip
  if (!clipY) {
    if (vi.IsYUY2())
      vi.width *= 2;
    else if (vi.IsY() || vi.IsYA()) { // only the Y plane is used
      // 4:4:4 in the source's sample format (CS_YV24, YUV444P10..16, PS, PH)
      vi.pixel_type = VideoInfo::CS_GENERIC_YUV444 | (vi.pixel_type & VideoInfo::CS_Sample_Bits_Mask);
    }
    else {
      vi.height <<= vi.GetPlaneHeightSubsampling(PLANAR_U);
      vi.width <<= vi.GetPlaneWidthSubsampling(PLANAR_U);
    }
    return;
  }

  // Y clip parameter exists, Y channel will be copied from that
  const VideoInfo& vi3 = clipY->GetVideoInfo();
  if (!vi3.IsYUV() && !vi3.IsYUVA())
    env->ThrowError("YToUV: Y clip: only Y, YA, YUV or YUVA data accepted");
  if (!SameSampleFormat(vi, vi3))
    env->ThrowError("YToUV: different U and Y clip bit depth");
  if (vi.IsYUY2() != vi3.IsYUY2())
    env->ThrowError("YToUV: YUY2 Clips must have same colorspace (UV & Y mismatch) !");

  if (vi.IsYUY2()) {
    if (vi3.height != vi.height)
      env->ThrowError("YToUV: Y clip does not have the same height of the UV clips! (YUY2 mode)");
    vi.width *= 2;
    if (vi3.width != vi.width)
      env->ThrowError("YToUV: Y clip does not have the double width of the UV clips!");
    return;
  }

  if (clipA) {
    // packed RGB with alpha: an intermediate ExtractA gives a greyscale clip in top-down row order
    if (clipA->GetVideoInfo().IsRGB32() || clipA->GetVideoInfo().IsRGB64())
      clipA = new SwapUVToY(clipA, SwapUVToY::AToY8, env);
    const VideoInfo& vi4 = clipA->GetVideoInfo();
    if (!(vi4.IsYUV() || vi4.IsYUVA() || vi4.IsPlanarRGBA()) || vi4.IsYUY2())
      env->ThrowError("YToUV: A clip: only Y, YA, YUV, YUVA, planar RGBA, RGB32 or RGB64 data accepted");
    if (vi4.width != vi3.width || vi4.height != vi3.height) // Y width == A width
      env->ThrowError("YToUV: different Y and A clip dimensions");
    if (!SameSampleFormat(vi4, vi3))
      env->ThrowError("YToUV: different Y and A clip bit depth");
  }

  // Autogenerate destination colorformat: 4:2:0 (CS_Sub_Width_2 and CS_Sub_Height_2 are 0, the subsampling bits
  // are or'd below) in the source's sample format (8..16 bit, 32 bit float, 16 bit float)
  vi.pixel_type = (clipA ? VideoInfo::CS_GENERIC_YUVA420 : VideoInfo::CS_GENERIC_YUV420) | (vi.pixel_type & VideoInfo::CS_Sample_Bits_Mask);

  // subsampling factor: Y/U size
  const int sub_w = vi3.width / vi.width;
  const int sub_h = vi3.height / vi.height;

  if (vi3.width == vi.width) // Y width == U width -> subsampling 1:1
    vi.pixel_type |= VideoInfo::CS_Sub_Width_1;
  else if (vi3.width == vi.width * 2) // Y width == U width*2 -> horiz. subsampling 2
    vi.width *= 2; // 4:2:0 subsampling CS_Sub_Width_2 is o.k.
  else if (vi3.width == vi.width * 4) { // Y width == U width*4 -> horiz. subsampling 4
    vi.pixel_type |= VideoInfo::CS_Sub_Width_4;
    vi.width *= 4; // final clip width is 4x of the U channel width
  }
  else
    env->ThrowError("YToUV: Video width ratio does not match any internal colorspace.");

  if (vi3.height == vi.height)
    vi.pixel_type |= VideoInfo::CS_Sub_Height_1;
  else if (vi3.height == vi.height * 2)
    vi.height *= 2; // 4:2:0 subsampling CS_Sub_Height_2 is o.k.
  else if (vi3.height == vi.height * 4) {
    vi.pixel_type |= VideoInfo::CS_Sub_Height_4;
    vi.height *= 4;
  }
  else
    env->ThrowError("YToUV: Video height ratio does not match any internal colorspace.");

  // Check valid pairs:
  // 1x1 (444), 2x1 (422), 2x2 (420), 4x1 (411), 1x2 (440), 4x4 (410)
  // To prevent "Filter attempted to create VideoFrame with invalid pixel_type"
  const bool valid_wh_pair = sub_h == 1 || (sub_h == 2 && sub_w <= 2) || (sub_h == 4 && sub_w == 4);
  if (!valid_wh_pair)
    env->ThrowError("YToUV: Video width and height ratio (%dx%d) does not match any internal colorspace.", sub_w, sub_h);
}

template <bool has_clipY>
static void yuy2_ytouv_c(const BYTE* src_y, const BYTE* src_u, const BYTE* src_v, BYTE* dstp, int pitch_y, int pitch_u, int pitch_v, int dst_pitch, int dst_rowsize, int height)
{
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < dst_rowsize; x += 4) {
      dstp[x + 0] = has_clipY ? src_y[x] : 0x7e;
      dstp[x + 1] = src_u[x / 2];
      dstp[x + 2] = has_clipY ? src_y[x + 2] : 0x7e;
      dstp[x + 3] = src_v[x / 2];
    }
    src_y += pitch_y;
    src_u += pitch_u;
    src_v += pitch_v;
    dstp += dst_pitch;
  }
}

PVideoFrame __stdcall SwapYToUV::GetFrame(int n, IScriptEnvironment* env) {
  PVideoFrame src = child->GetFrame(n, env);
  PVideoFrame dst = env->NewVideoFrameP(vi, &src);

  if (vi.IsYUY2()) {
    const BYTE* srcp_u = src->GetReadPtr();
    const int pitch_u = src->GetPitch();

    PVideoFrame srcv = clip->GetFrame(n, env);
    const BYTE* srcp_v = srcv->GetReadPtr();
    const int pitch_v = srcv->GetPitch();

    BYTE* dstp = dst->GetWritePtr();
    const int rowsize = dst->GetRowSize();
    const int dst_pitch = dst->GetPitch();

    if (clipY) {
      PVideoFrame srcy = clipY->GetFrame(n, env);
      const BYTE* srcp_y = srcy->GetReadPtr();
      const int pitch_y = srcy->GetPitch();
#ifdef INTEL_INTRINSICS
      if (env->GetCPUFlags() & CPUF_SSE2)
        yuy2_ytouv_sse2<true>(srcp_y, srcp_u, srcp_v, dstp, pitch_y, pitch_u, pitch_v, dst_pitch, rowsize, vi.height);
      else
#endif
        yuy2_ytouv_c<true>(srcp_y, srcp_u, srcp_v, dstp, pitch_y, pitch_u, pitch_v, dst_pitch, rowsize, vi.height);
    }
    else
      yuy2_ytouv_c<false>(nullptr, srcp_u, srcp_v, dstp, 0, pitch_u, pitch_v, dst_pitch, rowsize, vi.height);

    return dst;
  }

  // Planar:
  env->BitBlt(dst->GetWritePtr(PLANAR_U), dst->GetPitch(PLANAR_U),
    src->GetReadPtr(PLANAR_Y), src->GetPitch(PLANAR_Y), src->GetRowSize(PLANAR_Y), src->GetHeight(PLANAR_Y));

  src = clip->GetFrame(n, env);
  env->BitBlt(dst->GetWritePtr(PLANAR_V), dst->GetPitch(PLANAR_V),
    src->GetReadPtr(PLANAR_Y), src->GetPitch(PLANAR_Y), src->GetRowSize(PLANAR_Y), src->GetHeight(PLANAR_Y));

  if (clipA) {
    const VideoInfo& vi4 = clipA->GetVideoInfo();
    // own alpha plane if any (IsYUVA includes YA)
    const int source_plane = (vi4.IsPlanarRGBA() || vi4.IsYUVA()) ? PLANAR_A : PLANAR_Y;
    src = clipA->GetFrame(n, env);
    env->BitBlt(dst->GetWritePtr(PLANAR_A), dst->GetPitch(PLANAR_A),
      src->GetReadPtr(source_plane), src->GetPitch(source_plane), src->GetRowSize(source_plane), src->GetHeight(source_plane));
  }

  if (clipY) {
    src = clipY->GetFrame(n, env);
    env->BitBlt(dst->GetWritePtr(PLANAR_Y), dst->GetPitch(PLANAR_Y),
      src->GetReadPtr(PLANAR_Y), src->GetPitch(PLANAR_Y), src->GetRowSize(PLANAR_Y), src->GetHeight(PLANAR_Y));
    return dst;
  }

  // if no Y script was given, fill Y plane with neutral value
  // Luma = 126 (0x7e) in 8 bit limited range, converted to the actual bit depth like ConvertBits does:
  // a shift for integers, y8tof for float.
  BYTE* dstp = dst->GetWritePtr(PLANAR_Y);
  int rowsize = dst->GetRowSize(PLANAR_Y);
  int pitch = dst->GetPitch(PLANAR_Y);

  if (vi.ComponentSize() == 1)  // 8bit
    fill_plane<BYTE>(dstp, vi.height, rowsize, pitch, 0x7e);
  else if (vi.IsFloat16()) // 16 bit float: as 32 bit float, rounded
    fill_plane<uint16_t>(dstp, vi.height, rowsize, pitch, float_to_half(y8tof(0x7e)));
  else if (vi.ComponentSize() == 2) // 16bit
    fill_plane<uint16_t>(dstp, vi.height, rowsize, pitch, (uint16_t)(0x7e << (vi.BitsPerComponent() - 8)));
  else // 32bit(float)
    fill_plane<float>(dstp, vi.height, rowsize, pitch, y8tof(0x7e));

  // No Y clip means no alpha clip either. A YUVA clipU keeps its format, so make the alpha plane fully opaque.
  if (vi.IsYUVA()) {
    dstp = dst->GetWritePtr(PLANAR_A);
    rowsize = dst->GetRowSize(PLANAR_A);
    pitch = dst->GetPitch(PLANAR_A);

    if (vi.ComponentSize() == 1)  // 8bit
      fill_plane<BYTE>(dstp, vi.height, rowsize, pitch, 255);
    else if (vi.IsFloat16())
      fill_plane<uint16_t>(dstp, vi.height, rowsize, pitch, float_to_half(1.0f));
    else if (vi.ComponentSize() == 2) // 16bit
      fill_plane<uint16_t>(dstp, vi.height, rowsize, pitch, (uint16_t)((1 << vi.BitsPerComponent()) - 1));
    else // 32bit(float)
      fill_plane<float>(dstp, vi.height, rowsize, pitch, 1.0f);
  }

  return dst;
}

// AVS+: Combine planes free-style for all planar formats
AVSValue __cdecl CombinePlanes::CreateCombinePlanes(AVSValue args, void* user_data, IScriptEnvironment* env)
{
  int mode = (int)(intptr_t)(user_data);
  int target_planes_param = 0 + mode;
  int source_planes_param = 1 + mode;
  int pixel_type_param = 2 + mode;
  int sample_clip_param = 3 + mode;

  bool hasSampleClip = args[sample_clip_param].Defined();

  return new CombinePlanes(args[0].AsClip(),
    mode >= 2 ? args[1].AsClip() : nullptr,
    mode >= 3 ? args[2].AsClip() : nullptr,
    mode >= 4 ? args[3].AsClip() : nullptr,
    hasSampleClip ? args[sample_clip_param].AsClip() : nullptr,
    args[target_planes_param].AsString(""),
    args[source_planes_param].AsString(""),
    args[pixel_type_param].AsString(""),
    env);
}

CombinePlanes::CombinePlanes(PClip _child, PClip _clip2, PClip _clip3, PClip _clip4, PClip _sample,
  const char *_target_planes_str, const char *_source_planes_str, const char *_pixel_type, IScriptEnvironment* env)
  : GenericVideoFilter(_child)
{
  clips[0] = _child;
  clips[1] = _clip2;
  clips[2] = _clip3;
  clips[3] = _clip4;
  // planes(_planes), pixel_type(pixel_type)
  // getting target video format
  VideoInfo vi_default;
  memset(&vi_default, 0, sizeof(VideoInfo));

  bool videoFormatOverridden = false;

  if (_sample) {
    vi_default = _sample->GetVideoInfo();
    videoFormatOverridden = true;
  }
  else { // no sample video: format from first clip
    vi_default = child->GetVideoInfo();
  }
  // 1.) sample clip 2.) first clip 3.) pixel_type override
  // 4.) when input clips are greyscale, automatically use YUV(A)/RGB(A) depending on "planes" string
  if (*_pixel_type) {
    int i_pixel_type = GetPixelTypeFromName(_pixel_type);
    if (i_pixel_type == VideoInfo::CS_UNKNOWN)
      env->ThrowError("CombinePlanes: unknown pixel_type %s", _pixel_type);
    vi_default.pixel_type = i_pixel_type;
    videoFormatOverridden = true;
  }

  if (!vi_default.IsPlanar())
    env->ThrowError("CombinePlanes: output clip video format is not planar!");

  // autoconvert packed RGB or YUY2 inputs, in order to able to extract planes
  for (int i = 0; i < 4; i++) {
    if (!clips[i]) continue;
    const VideoInfo &vi_test = clips[i]->GetVideoInfo();
    if (vi_test.IsRGB() && !vi_test.IsPlanar()) {
      bool hasAlpha = vi_test.NumComponents() == 4;
      clips[i] = new PackedRGBtoPlanarRGB(clips[i], hasAlpha, hasAlpha);
    }
    else if (vi_test.IsYUY2()) {
      AVSValue emptyValue;
      clips[i] = new ConvertYUY2ToYV16_or_Y(clips[i], false /*to_y*/, env);
    }
  }

  int source_plane_count = (int)strlen(_source_planes_str); // no check here, can be 0
  int target_plane_count = (int)strlen(_target_planes_str);
  if (target_plane_count == 0)
    env->ThrowError("CombinePlanes: no target planes given!");
  int clip_count = clips[3] ? 4 : clips[2] ? 3 : clips[1] ? 2 : 1;
  if (target_plane_count < clip_count)
    env->ThrowError("CombinePlanes: more clips specified than target planes");

  // If no video format was forced and no input planes were given
  // and all the source clips are Y, then
  // we give it a try of easy greyscale->RGB(A) or YUV(A) conversion
  // depending on the _target_planes_str
  bool allIsGrey = true;
  for (int i = 0; i < clip_count; i++) {
    if (!clips[i]->GetVideoInfo().IsY()) {
      allIsGrey = false;
      break;
    }
  }

  if (!videoFormatOverridden && source_plane_count == 0) {
    if (allIsGrey) {
      // special case. Figure out RGB(A) or YUV(A) or Y
      bool allIsYUV = true;
      bool allIsRGB = true;
      bool hasY = false, hasA = false;
      for (int i = 0; i < target_plane_count; i++) {
        char ch = asciiToUpper(_target_planes_str[i]);
        if (ch == 'R' || ch == 'G' || ch == 'B') allIsYUV = false;
        if (ch == 'Y' || ch == 'U' || ch == 'V') allIsRGB = false;
        if (ch == 'Y') hasY = true;
        if (ch == 'A') hasA = true;
      }
      // exactly Y and A: Y+alpha
      const bool isYA = target_plane_count == 2 && hasY && hasA;
      if (allIsYUV || allIsRGB) {
        int new_pixel_type;
        if (isYA)
          new_pixel_type = VideoInfo::CS_GENERIC_YA;
        else if (allIsRGB)
          new_pixel_type = target_plane_count == 4 ? VideoInfo::CS_GENERIC_RGBAP : VideoInfo::CS_GENERIC_RGBP;
        else // if (allIsYUV)
          new_pixel_type = target_plane_count == 4 ? VideoInfo::CS_GENERIC_YUVA444 : VideoInfo::CS_GENERIC_YUV444;
        int bits_mask = clips[0]->GetVideoInfo().pixel_type & VideoInfo::CS_Sample_Bits_Mask;
        new_pixel_type |= bits_mask; // copy bit-depth from the first clip
        vi_default.pixel_type = new_pixel_type;
      }
    }
  }

  vi = vi_default;

  if(!vi_default.IsPlanar())
    env->ThrowError("CombinePlanes: target format must be planar!");

  if(target_plane_count > vi_default.NumComponents())
    env->ThrowError("CombinePlanes: too many target planes (%d)! Target video plane count is %d!", target_plane_count, vi_default.NumComponents());

  if(source_plane_count != 0 && source_plane_count != target_plane_count)
    env->ThrowError("CombinePlanes: source plane count must match with target plane count if provided!");

  // useful for later check
  bool targetIsYUV = vi_default.IsYUV() || vi_default.IsYUVA();
  bool targetHasAlpha = vi_default.IsYUVA() || vi_default.IsPlanarRGBA();
  bool targetIsY = vi_default.IsY();

  // class variables
  bits_per_pixel = vi_default.BitsPerComponent();
  pixelsize = vi_default.ComponentSize();
  planecount = target_plane_count;

  // if source plane is given, use it otherwise assume these
  const char * rgb_source_planes_str_def = "RGBA";
  // YA target: plane #1 is alpha
  const char * yuv_source_planes_str_def = allIsGrey ? "YYYY" : vi_default.IsYA() ? "YA" : "YUVA";

  int last_clip_index = 0;
  for (int i = 0; i < target_plane_count; i++) {
    char ch = asciiToUpper(_target_planes_str[i]);
    bool isRGB = ch == 'R' || ch == 'G' || ch == 'B';
    bool isYUV = ch == 'Y' || ch == 'U' || ch == 'V';
    bool isAlpha = ch == 'A';
    if(!isRGB && !isYUV && !isAlpha)
      env->ThrowError("CombinePlanes: invalid plane definifion :%s", planes);
    // targetIsYUV is also true for YA (IsYUVA(), check YA separately
    if((targetIsYUV && isRGB) || (!targetIsYUV && isYUV) || (!targetHasAlpha && isAlpha) || (targetIsY && ch!='Y') ||
      (vi_default.IsYA() && (ch=='U' || ch=='V')))
      env->ThrowError("CombinePlanes: target has no such plane %c", ch);

    int current_target_plane;
    switch (ch) {
    case 'R': current_target_plane = PLANAR_R; break;
    case 'G': current_target_plane = PLANAR_G; break;
    case 'B': current_target_plane = PLANAR_B; break;
    case 'A': current_target_plane = PLANAR_A; break;
    case 'Y': current_target_plane = PLANAR_Y; break;
    case 'U': current_target_plane = PLANAR_U; break;
    case 'V': current_target_plane = PLANAR_V; break;
    }
    target_planes[i] = current_target_plane;
    int target_plane_width = vi_default.width >> vi_default.GetPlaneWidthSubsampling(current_target_plane);
    int target_plane_height = vi_default.height >> vi_default.GetPlaneHeightSubsampling(current_target_plane);

    if (clips[i]) // source clip count can be less than target planes count
      last_clip_index = i; // last defined clip is used for the others

    // check source clips and optinally their plane order
    VideoInfo src_vi = clips[last_clip_index]->GetVideoInfo();

    if(src_vi.BitsPerComponent() != bits_per_pixel)
      env->ThrowError("CombinePlanes: source bit depth is different from %d", bits_per_pixel);
    if (src_vi.IsFloat16() != vi_default.IsFloat16()) // both 16 bits: integer and 16 bit float do not mix
      env->ThrowError("CombinePlanes: 16 bit float and 16 bit integer clips do not mix");

    bool sourceIsYUV = src_vi.IsYUV() || src_vi.IsYUVA();
    bool sourceHasAlpha = src_vi.IsYUVA() || src_vi.IsPlanarRGBA();
    bool sourceIsY = src_vi.IsY();
    // check source
    // source_plane_count is either 0 or == target_plane_count
    {
      char ch;
      if (source_plane_count > 0) // optinal! defaults are filled
        ch = asciiToUpper(_source_planes_str[i]);
      else if (sourceIsYUV)
        ch = asciiToUpper(yuv_source_planes_str_def[i]);
      else // rgb
        ch = asciiToUpper(rgb_source_planes_str_def[i]);
      bool isRGB = ch == 'R' || ch == 'G' || ch == 'B';
      bool isYUV = ch == 'Y' || ch == 'U' || ch == 'V';
      bool isAlpha = ch == 'A';
      if(!isRGB && !isYUV && !isAlpha)
        env->ThrowError("CombinePlanes: invalid source plane definifion :%s", planes);
      // Same YA/IsYUVA check like above
      if((sourceIsYUV && isRGB) || (!sourceIsYUV && isYUV) || (!sourceHasAlpha && isAlpha) || (sourceIsY && ch!='Y') ||
        (src_vi.IsYA() && (ch=='U' || ch=='V')))
        env->ThrowError("CombinePlanes: source has no such plane %c", ch);
      // todo lambda
      int current_source_plane;
      switch (ch) {
      case 'R': current_source_plane = PLANAR_R; break;
      case 'G': current_source_plane = PLANAR_G; break;
      case 'B': current_source_plane = PLANAR_B; break;
      case 'A': current_source_plane = PLANAR_A; break;
      case 'Y': current_source_plane = PLANAR_Y; break;
      case 'U': current_source_plane = PLANAR_U; break;
      case 'V': current_source_plane = PLANAR_V; break;
      }
      source_planes[i] = current_source_plane;
      // Detect the possible origin of the chroma siting information for the target U/V planes.
      // The source planes must be the U or V planes of a subsampled YUV clip with the same subsampling
      // as the target.
      // Source clip index is saved for later use, for copying its _ChromaLocation property to target.
      if ((current_target_plane == PLANAR_U || current_target_plane == PLANAR_V) &&
        (current_source_plane == PLANAR_U || current_source_plane == PLANAR_V) &&
        IsSubsampledYUV(src_vi) && IsSubsampledYUV(vi_default) && // YUY2 was already converted to planar YV16
        src_vi.GetPlaneWidthSubsampling(PLANAR_U) == vi_default.GetPlaneWidthSubsampling(PLANAR_U) &&
        src_vi.GetPlaneHeightSubsampling(PLANAR_U) == vi_default.GetPlaneHeightSubsampling(PLANAR_U))
        chroma_source_clip[current_target_plane == PLANAR_U ? 0 : 1] = last_clip_index;
      // check dimensions
      int source_plane_width = src_vi.width >> src_vi.GetPlaneWidthSubsampling(current_source_plane);
      int source_plane_height = src_vi.height >> src_vi.GetPlaneHeightSubsampling(current_source_plane);
      if(source_plane_width != target_plane_width || source_plane_height != target_plane_height)
        env->ThrowError("CombinePlanes: source and target plane dimensions are different");
    }
  }

  // Case: target U or V is not listed in 'planes'.
  // We keep the first clip's U/V plane as siting source,
  // if it has the same chroma subsampling as the target.
  const VideoInfo& vi_first = clips[0]->GetVideoInfo();
  if (IsSubsampledYUV(vi_default) && IsSubsampledYUV(vi_first) &&
    vi_first.GetPlaneWidthSubsampling(PLANAR_U) == vi_default.GetPlaneWidthSubsampling(PLANAR_U) &&
    vi_first.GetPlaneHeightSubsampling(PLANAR_U) == vi_default.GetPlaneHeightSubsampling(PLANAR_U)) {
    bool listedU = false, listedV = false;
    for (int i = 0; i < target_plane_count; i++) {
      if (target_planes[i] == PLANAR_U) listedU = true;
      if (target_planes[i] == PLANAR_V) listedV = true;
    }
    if (!listedU) chroma_source_clip[0] = 0;
    if (!listedV) chroma_source_clip[1] = 0;
  }

  // Decide is Subframe-magic zero-copy shortcut can be used.
  // (subframe: framebuffer is kept, but target frame plane pointers are shuffled from the source's ones)
  // It can be used only if the target has the source's dimensions and U/V geometry, and the source has
  // alpha when the target has.
  // The pitch conditions are checked per frame.
  {
    // planes #1 and #2: U and V (YUV) or B and R (planar RGB); not present in Y and YA
    const bool targetHasPlanes12 = vi_default.NumComponents() >= 3;
    const bool sourceHasPlanes12 = vi_first.NumComponents() >= 3;
    const bool targetHasA = vi_default.IsYUVA() || vi_default.IsPlanarRGBA(); // IsYUVA() includes YA
    const bool sourceHasA = vi_first.IsYUVA() || vi_first.IsPlanarRGBA();
    // planes #1/#2 subsampling; 0 for RGB, and for Y/YA (no such planes, safe to call)
    auto chromaSubsamplingW = [](const VideoInfo& v) { return (v.IsRGB() || v.NumComponents() < 3) ? 0 : v.GetPlaneWidthSubsampling(PLANAR_U); };
    auto chromaSubsamplingH = [](const VideoInfo& v) { return (v.IsRGB() || v.NumComponents() < 3) ? 0 : v.GetPlaneHeightSubsampling(PLANAR_U); };
    subframe_possible = !clips[1] &&
      vi_default.NumComponents() <= vi_first.NumComponents() &&
      vi_default.width == vi_first.width && vi_default.height == vi_first.height &&
      (!targetHasPlanes12 || (sourceHasPlanes12 &&
        chromaSubsamplingW(vi_default) == chromaSubsamplingW(vi_first) &&
        chromaSubsamplingH(vi_default) == chromaSubsamplingH(vi_first))) &&
      (!targetHasA || sourceHasA);
  }
}


PVideoFrame __stdcall CombinePlanes::GetFrame(int n, IScriptEnvironment* env) {

  VideoInfo vi_src = clips[0]->GetVideoInfo();

  // Frame properties come from the first clip; _ChromaLocation follows the U/V source clips:
  // - target not subsampled (Y, YA, 4:4:4, RGB): removed
  // - U/V from a U/V plane of a same-subsampled clip: that clip's value (or removed if none)
  // - U and V sources disagree: removed
  // - unlisted U/V plane: taken from the first clip
  // - no sited U/V source (e.g. from Y planes): first clip's value kept
  const bool targetHasSiting = IsSubsampledYUV(vi) || vi.IsYUY2();

  const int clipU = chroma_source_clip[0]; // indexes, -1 if none
  const int clipV = chroma_source_clip[1];

  // _ChromaLocation of the U and V source frames, noted when the frames are fetched anyway.
  // Values are kept instead of frame references: an extra reference would make
  // the reused source frames non-writable (see the IsWritable() shortcuts below).
  bool notedU = false, notedV = false;
  bool hasChromaLocationSpecifiedByU = false;
  bool hasChromaLocationSpecifiedByV = false;
  int ChromaLocationSpecifiedByU = 0;
  int ChromaLocationSpecifiedByV = 0;

  auto readChromaLocation = [&](const PVideoFrame& f, bool& has, int& loc) {
    const AVSMap* props = env->getFramePropsRO(f);
    has = env->propNumElements(props, "_ChromaLocation") > 0;
    if (has)
      loc = (int)env->propGetIntSaturated(props, "_ChromaLocation", 0, nullptr);
  };
  auto noteChromaLocation = [&](int clip_index, const PVideoFrame& frame) {
    if (!targetHasSiting || !frame)
      return;
    if (clip_index == clipU && !notedU) { readChromaLocation(frame, /*ref*/hasChromaLocationSpecifiedByU, /*ref*/ChromaLocationSpecifiedByU); notedU = true; }
    if (clip_index == clipV && !notedV) { readChromaLocation(frame, /*ref*/hasChromaLocationSpecifiedByV, /*ref*/ChromaLocationSpecifiedByV); notedV = true; }
  };

  // useful lambda to set or remove _ChromaLocation in the target frame's properties
  auto fixProps = [&](PVideoFrame& frame) {
    if (!targetHasSiting) {
      env->propDeleteKey(env->getFramePropsRW(frame), "_ChromaLocation");
      return;
    }
    if (clipU < 0 && clipV < 0)
      return; // no siting info in the U/V sources: keep the first clip's
    // values were noted right after the frames' GetFrame (every path fetches all clips it uses)
    const bool disagree = clipU >= 0 && clipV >= 0 && (hasChromaLocationSpecifiedByU != hasChromaLocationSpecifiedByV || (hasChromaLocationSpecifiedByU && ChromaLocationSpecifiedByU != ChromaLocationSpecifiedByV));
    const bool hasChromaLocationSpecified = clipU >= 0 ? hasChromaLocationSpecifiedByU : hasChromaLocationSpecifiedByV;
    const int actualChromaLocation = clipU >= 0 ? ChromaLocationSpecifiedByU : ChromaLocationSpecifiedByV;
    AVSMap* props = env->getFramePropsRW(frame);
    if (disagree || !hasChromaLocationSpecified)
      env->propDeleteKey(props, "_ChromaLocation");
    else
      env->propSetInt(props, "_ChromaLocation", actualChromaLocation, AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
  };

  // check if fast Subframe magic can replace BitBlt
  if (subframe_possible) // single clip; YUV<->RGB, YUVA<->RGBA, YUV->Y, plane shuffles
  {
    // we have only one clip, plane shuffle is valid if target has less plane that defined in source
    PVideoFrame src = clips[0]->GetFrame(n, env);
    noteChromaLocation(0, src); // clip index 0: source clip

    int planes_y[4] = { PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A };
    int planes_r[4] = { PLANAR_G, PLANAR_B, PLANAR_R, PLANAR_A };
    int planes_ya[2] = { PLANAR_Y, PLANAR_A };
    int* planes = vi_src.IsYA() ? planes_ya : (vi_src.IsYUV() || vi_src.IsYUVA()) ? planes_y : planes_r;

    int Offsets[4] = {};
    int Pitches[4] = {}, NewPitches[4] = {};
    int RowSizes[4] = {}, NewRowSizes[4] = {};

    int RelOffsets[4] = {};

    // Fill by logical position (Y=0,U=1,V=2,A=3)
    // Instead of physical (YA: A is physical 1, logical 3)
    for (int i = 0; i < vi_src.NumComponents(); i++) {
      const int plane = planes[i];
      int logical_index;
      switch (plane) {
      case PLANAR_Y: case PLANAR_G: logical_index = 0; break;
      case PLANAR_U: case PLANAR_B: logical_index = 1; break;
      case PLANAR_V: case PLANAR_R: logical_index = 2; break;
      default: /* PLANAR_A */       logical_index = 3; break;
      }
      Offsets[logical_index] = src->GetOffset(plane);
      Pitches[logical_index] = NewPitches[logical_index] = src->GetPitch(plane);
      RowSizes[logical_index] = NewRowSizes[logical_index] = src->GetRowSize(plane);
      RelOffsets[logical_index] = 0;
    }

    for (int i = 0; i < planecount; i++) {
      int target_plane = target_planes[i];
      int source_plane = source_planes[i];
      int target_index, source_index;
      switch (target_plane) {
      case PLANAR_Y: case PLANAR_G: target_index = 0; break;
      case PLANAR_U: case PLANAR_B: target_index = 1; break;
      case PLANAR_V: case PLANAR_R: target_index = 2; break;
      case PLANAR_A: target_index = 3; break;
      }
      switch (source_plane) {
      case PLANAR_Y: case PLANAR_G: source_index = 0; break;
      case PLANAR_U: case PLANAR_B: source_index = 1; break;
      case PLANAR_V: case PLANAR_R: source_index = 2; break;
      case PLANAR_A: source_index = 3; break;
      }
      // !! if offsets would be size_t, be cautious when you subtract two unsigned size_t variables
      RelOffsets[target_index] = Offsets[source_index] - Offsets[target_index];
      NewPitches[target_index] = Pitches[source_index];
      NewRowSizes[target_index] = RowSizes[source_index];
      // Y            U           V          A
      // 10         1010        2010       3010     offsets
      // src: AUVY target: YVUA
      // 3010-10   2010-1010  1010-2010    10-3010
      //  3000     =+1000      =-1000      =-3000   reloffsets
      //  3010       2010        1010       10      new offsets inside
    }

    // planes #1/#2 (U/V or B/R) share one pitch, alpha gets the Y pitch: if the chosen source planes do not
    // match that, fall through to the copying paths below.
    const bool targetHasPlanes12 = vi.NumComponents() >= 3; // U/V or B/R
    const bool targetHasA = vi.IsYUVA() || vi.IsPlanarRGBA();
    if ((!targetHasPlanes12 || NewPitches[1] == NewPitches[2]) && (!targetHasA || NewPitches[3] == NewPitches[0]))
    {
      PVideoFrame dst;
      if (vi.NumComponents() == 4) {
        dst = env->SubframePlanarA(src, RelOffsets[0], NewPitches[0], NewRowSizes[0], src->GetHeight(),
          RelOffsets[1], RelOffsets[2], NewPitches[1], RelOffsets[3]);
      }
      else if (vi.NumComponents() == 3) {
        dst = env->SubframePlanar(src, RelOffsets[0], NewPitches[0], NewRowSizes[0], src->GetHeight(),
          RelOffsets[1], RelOffsets[2], NewPitches[1]);
      }
      else if (vi.IsYA()) {
        // dummy 0 offset/pitch for the unused U/V args.
        dst = env->SubframePlanarA(src, RelOffsets[0], NewPitches[0], NewRowSizes[0], src->GetHeight(),
          0, 0, 0, RelOffsets[3]);
      }
      else {
        dst = env->Subframe(src, RelOffsets[0], NewPitches[0], NewRowSizes[0], src->GetHeight());
      }

      // RGB(A)<->YUV(A) color space conversion can't be caught by Subframe...()
      dst->AmendPixelType(vi.pixel_type);
      fixProps(dst); // safe to modify props after a subframe

      return dst;
    }
  }
  // end of SubFrame optimization

  // check if first clip could be used as the target clip
  PVideoFrame src = clips[0]->GetFrame(n, env);
  PVideoFrame src1 = clips[1] ? clips[1]->GetFrame(n, env) : nullptr;
  noteChromaLocation(0, src);
  noteChromaLocation(1, src1); // handles nullptr frame

  // case 1: when Y is kept from the original clip and other planes may be merged
  if (vi_src.IsSameColorspace(vi) && target_planes[0] == source_planes[0]) {
    // source (clip#0) has the same format as the target, and the first plane is the same
    // luma (Y) comes w/o BitBlt. Only U and V (and optionally A) is copied.
    if (src->IsWritable()) // we are the only one
    {
      src->AmendPixelType(vi.pixel_type);

      PVideoFrame src_other = nullptr;
      bool writeptr_obtained = false;

      for (int i = 1; i < planecount; i++) {
        int target_plane = target_planes[i];
        int source_plane = source_planes[i];

        if (clips[i]) { // source clips can be less than defined planes
          if (!writeptr_obtained) {
            src->GetWritePtr(PLANAR_Y); //Must be requested BUT only if we actually do something
            writeptr_obtained = true;
          }

          if (i == 1)
            src_other = src1; // already requested
          else
          {
            src_other = clips[i]->GetFrame(n, env); // last defined clip is used for the others
            noteChromaLocation(i, src_other);
          }
        }

        if (src_other) {
          env->BitBlt(src->GetWritePtr(target_plane), src->GetPitch(target_plane),
            src_other->GetReadPtr(source_plane), src_other->GetPitch(source_plane), src_other->GetRowSize(source_plane), src_other->GetHeight(source_plane));
        } else {
          // we are still at the first (master) clip, no need for plane copy
        }
      }

      fixProps(src);
      return src;
    }
  }
  else if (clips[1] && !clips[2]){
    // Try to optimize a MergeLuma case, where luma comes from Y (can even be a format of single plane), 
    // Clip a's UV is kept.
    // MergeLuma's speed gain: if 'a' is IsWritable() then there is no need for BitBlt chroma planes.
    // We can only make a BitBlt from Y.
    // We'd like to recognize the following scenario
    // Output YUV:
    // - Y from clip #0 (format:Y)
    // - UV from clip #1 (format YUV420, same as output)
    // planes: "YUV"
    // 
    // clip #0 format does not match with the output, maybe it is a single plane
    // let's try with the second (clip #1) if it can be used
    // Optimization trick is intentionally not extended to Y+A (IsYA(), NumComponents()==2)
    // All target planes must be listed: target_planes[] is filled only up to planecount, and an
    // unlisted plane must not keep clip #1's content (it is the first clip's, see below).
    if (clips[1]->GetVideoInfo().IsSameColorspace(vi) && planecount == vi.NumComponents() &&
      // the rest plane IDs are matching between source and target
      vi.NumComponents() >= 3 && target_planes[1] == source_planes[1] && target_planes[2] == source_planes[2] &&
      (vi.NumComponents() < 4 || (vi.NumComponents() == 4 && target_planes[3] == source_planes[3])))
    {
      if (src1->IsWritable()) // we are the only one
      {
        src1->AmendPixelType(vi.pixel_type);

        src1->GetWritePtr(PLANAR_Y); //Must be requested BUT only if we actually do something

        int target_plane = target_planes[0];
        int source_plane = source_planes[0];

        // Copy from first clip
        env->BitBlt(src1->GetWritePtr(target_plane), src1->GetPitch(target_plane),
          src->GetReadPtr(source_plane), src->GetPitch(source_plane), src->GetRowSize(source_plane), src->GetHeight(source_plane));

        env->copyFrameProps(src, src1);
        fixProps(src1);

        return src1;
      }
    }
  }

  PVideoFrame dst = env->NewVideoFrame(vi);
  bool propCopied = false;

  // Target planes not listed in 'planes': copy from the first clip, like the in-place paths
  // (Subframe, writable first frame) keep them, matched by plane slot (Y/G, U/B, V/R, A).
  // If the first clip has no plane of the same size at that slot, it is filled with a neutral value.
  {
    const int planes_yuv[4] = { PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A };
    const int planes_rgb[4] = { PLANAR_G, PLANAR_B, PLANAR_R, PLANAR_A };
    const int planes_ya[2] = { PLANAR_Y, PLANAR_A };
    const int* all_planes = vi.IsYA() ? planes_ya : vi.IsRGB() ? planes_rgb : planes_yuv;
    auto slotOf = [](int plane) {
      switch (plane) {
      case PLANAR_Y: case PLANAR_G: return 0;
      case PLANAR_U: case PLANAR_B: return 1;
      case PLANAR_V: case PLANAR_R: return 2;
      default: return 3; // PLANAR_A
      }
    };
    // the plane of format v at a slot, 0 if it has none
    auto planeAtSlot = [](const VideoInfo& v, int slot) -> int {
      const bool hasA = v.IsYUVA() || v.IsPlanarRGBA(); // IsYUVA() includes YA
      if (slot == 3) return hasA ? PLANAR_A : 0;
      if (v.IsRGB()) return slot == 0 ? PLANAR_G : slot == 1 ? PLANAR_B : PLANAR_R;
      if (slot == 0) return PLANAR_Y;
      if (v.IsY() || v.IsYA()) return 0;
      return slot == 1 ? PLANAR_U : PLANAR_V;
    };
    for (int k = 0; k < vi.NumComponents(); k++) {
      const int plane = all_planes[k];
      bool listed = false;
      for (int i = 0; i < planecount; i++)
        if (target_planes[i] == plane) listed = true;
      if (listed)
        continue;
      // unlisted! Either copy from the first clip or fill with neutral value
      BYTE* dstp = dst->GetWritePtr(plane);
      const int dst_pitch = dst->GetPitch(plane);
      const int rowsize = dst->GetRowSize(plane);
      const int height = dst->GetHeight(plane);
      // Same family: the slot gives the same plane. YUV <-> RGB: it gives the plane the
      // Subframe path takes (e.g. B from U), so the result does not depend on the path taken.
      const int src_plane = planeAtSlot(vi_src, slotOf(plane));
      if (src_plane && src->GetRowSize(src_plane) == rowsize && src->GetHeight(src_plane) == height) {
        env->BitBlt(dstp, dst_pitch, src->GetReadPtr(src_plane), src->GetPitch(src_plane), rowsize, height);
        continue;
      }
      const bool isChroma = plane == PLANAR_U || plane == PLANAR_V;
      const bool isAlpha = plane == PLANAR_A;
      // neutral: half for U/V, opaque for A, black for the rest (Y,R,G,B).
      // Black is per-frame _ColorRange dependent. (0 or 16d)
      bool fullRange;
      {
        const AVSMap* props = env->getFramePropsRO(src);
        if (env->propNumElements(props, "_Range") > 0)
          fullRange = env->propGetIntSaturated(props, "_Range", 0, nullptr) == ColorRange_e::AVS_RANGE_FULL;
        else
          fullRange = vi.IsRGB(); // YUV default false, RGB true
      }
      if (pixelsize == 1)
        fill_plane<uint8_t>(dstp, height, rowsize, dst_pitch,
          (uint8_t)(isChroma ? 128 : isAlpha ? 255 : fullRange ? 0 : 16));
      else if (vi.IsFloat16()) // 16 bit float: as 32 bit float, rounded
        fill_plane<uint16_t>(dstp, height, rowsize, dst_pitch,
          float_to_half(isChroma ? 0.0f : isAlpha ? 1.0f : fullRange ? 0.0f : y8tof(16)));
      else if (pixelsize == 2)
        fill_plane<uint16_t>(dstp, height, rowsize, dst_pitch,
          (uint16_t)(isChroma ? (1 << (bits_per_pixel - 1)) : isAlpha ? ((1 << bits_per_pixel) - 1) : fullRange ? 0 : (16 << (bits_per_pixel - 8))));
      else
        fill_plane<float>(dstp, height, rowsize, dst_pitch,
          isChroma ? 0.0f : isAlpha ? 1.0f : fullRange ? 0.0f : y8tof(16));
    }
  }

  for (int i = 0; i < planecount; i++) {
    if (clips[i]) { // source clips can be less than defined planes
      if (i > 0) { // clip #0 was already requested
        if (i == 1) // clip #1 was already requested
          src = src1;
        else
        {
          src = clips[i]->GetFrame(n, env); // last defined clip is used for the others
          noteChromaLocation(i, src);
        }
      }
  
      if (!propCopied) {
        env->copyFrameProps(src, dst);
        propCopied = true;
      }
    }

    int target_plane = target_planes[i];
    int source_plane = source_planes[i];

    env->BitBlt(dst->GetWritePtr(target_plane), dst->GetPitch(target_plane),
      src->GetReadPtr(source_plane), src->GetPitch(source_plane), src->GetRowSize(source_plane), src->GetHeight(source_plane));
  }

  fixProps(dst);
  return dst;
}
