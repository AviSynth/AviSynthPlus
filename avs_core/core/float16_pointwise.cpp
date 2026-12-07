// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

#include "float16_pointwise.h"
#include "float16.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

// The 32 bit float pixel type of the same family, 4:4:4 (a pointwise filter does not depend on subsampling)
static int Float32Family444(const VideoInfo& vi)
{
  if (vi.IsYA()) return VideoInfo::CS_YAS;
  if (vi.IsY()) return VideoInfo::CS_Y32;
  if (vi.IsPlanarRGBA()) return VideoInfo::CS_RGBAPS;
  if (vi.IsPlanarRGB()) return VideoInfo::CS_RGBPS;
  if (vi.IsYUVA()) return VideoInfo::CS_YUVA444PS;
  return VideoInfo::CS_YUV444PS;
}

static int PlanesOf(const VideoInfo& vi, int planes[4])
{
  static const int yuva[4] = { PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A };
  static const int rgba[4] = { PLANAR_G, PLANAR_B, PLANAR_R, PLANAR_A };
  static const int ya[2] = { PLANAR_Y, PLANAR_A };
  const int* p = vi.IsYA() ? ya : vi.IsRGB() ? rgba : yuva;
  const int n = vi.IsYA() ? 2 : vi.NumComponents();
  for (int i = 0; i < n; i++) planes[i] = p[i];
  return n;
}

// 256x256, 32 bit float, every plane: sample (x, y) = the 16 bit float code y * 256 + x, widened
class Float16CodesClip : public IClip {
  VideoInfo vi;
public:
  explicit Float16CodesClip(const VideoInfo& half_vi)
  {
    memset(&vi, 0, sizeof(vi));
    vi.width = 256;
    vi.height = 256;
    vi.pixel_type = Float32Family444(half_vi);
    vi.fps_numerator = 25;
    vi.fps_denominator = 1;
    vi.num_frames = 1;
  }
  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override
  {
    AVS_UNUSED(n);
    PVideoFrame frame = env->NewVideoFrame(vi);
    int planes[4];
    const int np = PlanesOf(vi, planes);
    for (int i = 0; i < np; i++) {
      BYTE* p = frame->GetWritePtr(planes[i]);
      const int pitch = frame->GetPitch(planes[i]);
      for (int y = 0; y < 256; y++) {
        float* row = reinterpret_cast<float*>(p + (size_t)y * pitch);
        for (int x = 0; x < 256; x++)
          row[x] = half_to_float((uint16_t)(y * 256 + x));
      }
    }
    return frame;
  }
  bool __stdcall GetParity(int) override { return false; }
  void __stdcall GetAudio(void*, int64_t, int64_t, IScriptEnvironment*) override {}
  int __stdcall SetCacheHints(int cachehints, int) override { return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0; }
  const VideoInfo& __stdcall GetVideoInfo() override { return vi; }
};

// The 16 bit float clip through one table per plane (identity tables are skipped, constant ones fill)
class Float16PlaneLut : public GenericVideoFilter {
  int planes[4];
  int num_planes;
  std::vector<uint16_t> lut[4]; // empty: identity
  bool constant[4];             // every entry the same (e.g. Greyscale's chroma): a fill
  Float16FramePost frame_post;
public:
  Float16PlaneLut(PClip _child, PVideoFrame table_frame, const Float16FramePost& _frame_post)
    : GenericVideoFilter(_child), frame_post(_frame_post)
  {
    num_planes = PlanesOf(vi, planes);
    for (int i = 0; i < num_planes; i++) {
      std::vector<uint16_t> t(65536);
      const BYTE* p = table_frame->GetReadPtr(planes[i]);
      const int pitch = table_frame->GetPitch(planes[i]);
      for (int y = 0; y < 256; y++)
        memcpy(&t[y * 256], p + (size_t)y * pitch, 256 * sizeof(uint16_t));
      bool identity = true, same = true;
      for (int c = 0; c < 65536; c++) {
        identity = identity && t[c] == c;
        same = same && t[c] == t[0];
      }
      constant[i] = same;
      if (!identity) lut[i] = std::move(t);
    }
  }
  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override
  {
    PVideoFrame frame = child->GetFrame(n, env);
    env->MakeWritable(&frame);
    for (int i = 0; i < num_planes; i++) {
      if (lut[i].empty()) continue;
      const uint16_t* t = lut[i].data();
      BYTE* p = frame->GetWritePtr(planes[i]);
      const int pitch = frame->GetPitch(planes[i]);
      const int width = frame->GetRowSize(planes[i]) / (int)sizeof(uint16_t);
      const int height = frame->GetHeight(planes[i]);
      for (int y = 0; y < height; y++) {
        uint16_t* row = reinterpret_cast<uint16_t*>(p + (size_t)y * pitch);
        if (constant[i])
          std::fill_n(row, width, t[0]);
        else
          for (int x = 0; x < width; x++)
            row[x] = t[row[x]];
      }
    }
    if (frame_post)
      frame_post(frame, env);
    return frame;
  }
  int __stdcall SetCacheHints(int cachehints, int) override { return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0; }
};

static PClip ConvertBitsTo(PClip c, double bits, IScriptEnvironment* env)
{
  // 32 as int, 16.0 as float: the float type selects the 16 bit float target
  AVSValue a[2] = { c, bits == 32.0 ? AVSValue(32) : AVSValue(bits) };
  return env->Invoke("ConvertBits", AVSValue(a, 2)).AsClip();
}

} // namespace

PClip Float16ToFloat32(PClip half, IScriptEnvironment* env)
{
  return ConvertBitsTo(half, 32.0, env);
}

PClip Float16Pointwise(PClip half, bool pointwise, const std::function<PClip(PClip)>& make, IScriptEnvironment* env,
  const Float16FramePost& frame_post)
{
  const VideoInfo& hvi = half->GetVideoInfo();
  if (pointwise) {
    PClip codes = new Float16CodesClip(hvi);
    PClip f = make(codes);
    const VideoInfo& fvi = f->GetVideoInfo();
    const VideoInfo& cvi = codes->GetVideoInfo();
    if (fvi.pixel_type == cvi.pixel_type && fvi.width == cvi.width && fvi.height == cvi.height) {
      PVideoFrame table_frame = ConvertBitsTo(f, 16.0, env)->GetFrame(0, env);
      return new Float16PlaneLut(half, table_frame, frame_post);
    }
  }
  // the central wrap's steps
  PClip f = make(ConvertBitsTo(half, 32.0, env));
  if (f->GetVideoInfo().BitsPerComponent() != 32 || !f->GetVideoInfo().IsFloatSample())
    return f;
  return ConvertBitsTo(f, 16.0, env);
}

PClip Float32ToFloat16(PClip f, IScriptEnvironment* env)
{
  return ConvertBitsTo(f, 16.0, env);
}

namespace {

// The base frame with a window (x, y: on the chroma grid) replaced by the window clip's frame
class Float16PasteClip : public GenericVideoFilter {
  PClip window;
  int x, y;
public:
  Float16PasteClip(PClip base, PClip _window, int _x, int _y)
    : GenericVideoFilter(base), window(_window), x(_x), y(_y) {}

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override
  {
    PVideoFrame dst = child->GetFrame(n, env);
    PVideoFrame src = window->GetFrame(n, env);
    env->MakeWritable(&dst);
    int planes[4];
    const int np = vi.IsPlanar() ? PlanesOf(vi, planes) : 0;
    for (int i = 0; i < np; i++) {
      const int p = planes[i];
      const int xs = (p == PLANAR_U || p == PLANAR_V) ? vi.GetPlaneWidthSubsampling(p) : 0;
      const int ys = (p == PLANAR_U || p == PLANAR_V) ? vi.GetPlaneHeightSubsampling(p) : 0;
      const int pitch = dst->GetPitch(p);
      env->BitBlt(dst->GetWritePtr(p) + (y >> ys) * pitch + (x >> xs) * 2, pitch,
        src->GetReadPtr(p), src->GetPitch(p), src->GetRowSize(p), src->GetHeight(p));
    }
    return dst;
  }

  int __stdcall SetCacheHints(int cachehints, int frame_range) override
  {
    return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
  }
};

} // namespace

PClip Float16Paste(PClip base, PClip window, int x, int y)
{
  return new Float16PasteClip(base, window, x, y);
}
