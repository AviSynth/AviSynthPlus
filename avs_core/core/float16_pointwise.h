// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// 16 bit float for pointwise filters (Levels, Limiter, RGBAdjust, ColorYUV, Invert, Greyscale): a 16 bit float
// sample has 65536 codes, so a filter whose output sample depends only on the input sample of the same plane is
// one table per plane.
// The table is made by the filter's own 32 bit float code: the filter runs once on a 256x256 4:4:4 32 bit float
// frame holding every 16 bit float code, then ConvertBits(16.0). Each entry is the bits the central wrap
// (ConvertBits(32), filter, ConvertBits(16.0)) gives for that code, on the same CPU path.
// Not pointwise (dither, position or frame dependent options): the same wrap, here.

#ifndef __AVS_FLOAT16_POINTWISE_H__
#define __AVS_FLOAT16_POINTWISE_H__

#include <avisynth.h>
#include <functional>

// make: creates the filter on a 32 bit float clip (its 32 bit float code). half: the 16 bit float source.
// pointwise: the filter's output sample is a function of the same plane's input sample only (no position, frame
// number or other plane), and the 32 bit float output has the input's format.
// frame_post (optional, table path): called on each output frame, for the frame properties the filter writes
// (the table path passes the source frame's properties on).
typedef std::function<void(PVideoFrame& frame, IScriptEnvironment* env)> Float16FramePost;
PClip Float16Pointwise(PClip half, bool pointwise, const std::function<PClip(PClip)>& make, IScriptEnvironment* env,
  const Float16FramePost& frame_post = Float16FramePost());

// ConvertBits(32): exact widening of a 16 bit float clip
PClip Float16ToFloat32(PClip half, IScriptEnvironment* env);
PClip Float32ToFloat16(PClip f, IScriptEnvironment* env);

// base (16 bit float) with the window at x, y (luma samples, on the chroma grid) replaced by window's frames
// (same format). Frame properties: base's.
PClip Float16Paste(PClip base, PClip window, int x, int y);

#endif // __AVS_FLOAT16_POINTWISE_H__
