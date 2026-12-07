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

// Overlay (c) 2003, 2004 by Klaus Post

#ifndef __Overlay_h
#define __Overlay_h

#include <avisynth.h>
#include "overlayfunctions.h"
#include "blend_common.h"


class Overlay : public GenericVideoFilter
/**
  *
**/
{
public:
  Overlay(PClip _child, AVSValue args, IScriptEnvironment *env);
  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override;
  ~Overlay();
  static AVSValue __cdecl Create(AVSValue args, void*, IScriptEnvironment* env);
  static AVSValue CreateNoHalf(AVSValue args, void*, IScriptEnvironment* env); // Create without 16 bit float

  int __stdcall SetCacheHints(int cachehints, int frame_range) override
  {
    AVS_UNUSED(frame_range);
    return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
  }

private:
  void SetOfModeByName(const char* name, IScriptEnvironment* env);
  OverlayFunction* SelectFunction();
  static void ClipFrames(ImageOverlayInternal* input, ImageOverlayInternal* overlay, int x, int y);
  static void FetchConditionals(IScriptEnvironment* env, int*, float *, int*, int*, bool, const char *);

  VideoInfo overlayVi;
  VideoInfo maskVi;
  VideoInfo inputVi;
  VideoInfo outputVi;
  VideoInfo viInternalWorkingFormat;
  VideoInfo viInternalOverlayWorkingFormat; // different size

  PClip overlay;
  PClip mask;
  int opacity;
  float opacity_f;
  bool greymask;
  bool ignore_conditional;
  bool full_range;
  int offset_x, offset_y;
  bool use444; // conversionless support
  const char* condVarSuffix;

  const char* name; // Blend parameter

  int pixelsize;
  int bits_per_pixel;
  int of_mode;

  const char* output_pixel_format_override;

  // `placement` string parameter resolved: chroma location (ChromaLocation_e) of the base clip and
  // the output. Passed as ChromaInPlacement/ChromaOutPlacement to the ConvertToYUV4xx calls.
  // The overlay clip/mask are re-sited to it (see getClipChromaLocation).
  int chromaLocation;

  // true: chromaLocation really describes the base clip: it is subsampled YUV (its own
  // _ChromaLocation or format default), or 'placement' was given explicitly (not "auto").
  // false: non-subsampled base (RGB, 444, Y) and no 'placement': chromaLocation is only a
  // 'left' fallback. Then a subsampled 'output' format gets that output format's own default
  // siting instead (e.g. 'top' for 440), see the output conversion in Create.
  bool chromaLocationDefined;

  // chromaLocation mapped to the mask downsampling kernel variant for the internal working
  // format (chromaLocationToMaskPlacement): PLACEMENT_MPEG2, PLACEMENT_MPEG1 or PLACEMENT_TOPLEFT.
  // The actual kernel further depends on the format (resolveChromaMaskMode).
  int placement;

  bool isInternalRGB; // must be planar rgb
  bool isInternalGrey;
  bool isInternal444;
  bool isInternal422;
  bool isInternal420;
  bool isInternal411;
  bool isInternal440;
  bool isInternal410;

  PClip child444;

};


#endif //Overlay_h
