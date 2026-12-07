// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

#include "float16_wrap.h"
#include "internal.h"
#include <cstring>
#include <vector>

// index of a named parameter ("[name]x") in a parameter type string, -1 if none
static int FindParamIndex(const char* param_types, const char* name)
{
  const size_t len = strlen(name);
  int index = 0;
  for (const char* p = param_types; *p; ++p) {
    if (*p == '*' || *p == '+')
      continue;
    if (*p == '[') {
      const char* q = strchr(p + 1, ']');
      if (!q) break;
      if ((size_t)(q - (p + 1)) == len && !_strnicmp(p + 1, name, len))
        return index;
      p = q + 1; // the type character
      if (!*p) break;
    }
    index++;
  }
  return -1;
}

static bool IsFloat16Clip(const AVSValue& v)
{
  return v.IsClip() && v.AsClip()->GetVideoInfo().IsFloat16();
}

static bool IsFloat16PixelType(int pixel_type)
{
  return (pixel_type & VideoInfo::CS_PLANAR) && (pixel_type & VideoInfo::CS_Sample_Bits_Mask) == VideoInfo::CS_Sample_Bits_F16;
}

static AVSValue ToFloat32(const AVSValue& clip, IScriptEnvironment* env)
{
  // exact widening; fulls omitted: the range follows the frames
  AVSValue a[2] = { clip, 32 };
  return env->Invoke("ConvertBits", AVSValue(a, 2));
}

AVSValue ApplyWithFloat16Wrap(const Function* f, AVSValue&& args, IScriptEnvironment* env,
  AVSValue (*apply)(const Function* f, AVSValue&& args, void* ctx), void* ctx)
{
  const Float16WrapInfo info = GetBuiltinFloat16WrapInfo(f);
  if (info.mode == Float16WrapMode::None || !args.IsArray())
    return apply(f, std::move(args), ctx);

  const int n = args.ArraySize();
  // 16 bit float clips among the arguments, also in clip arrays ("c+", "c*")
  bool any_half = false;
  for (int i = 0; i < n && !any_half; i++) {
    const AVSValue& v = args[i];
    if (IsFloat16Clip(v))
      any_half = true;
    else if (v.IsArray())
      for (int k = 0; k < v.ArraySize(); k++)
        if (IsFloat16Clip(v[k])) { any_half = true; break; }
  }
  // an output format parameter naming a 16 bit float format
  const int fmt_index = info.format_param ? FindParamIndex(f->param_types, info.format_param) : -1;
  const bool fmt_given = fmt_index >= 0 && fmt_index < n && args[fmt_index].IsString();
  const int fmt_pixel_type = fmt_given ? GetPixelTypeFromName(args[fmt_index].AsString()) : VideoInfo::CS_UNKNOWN;
  const bool fmt_half = IsFloat16PixelType(fmt_pixel_type);

  if (!any_half && !fmt_half)
    return apply(f, std::move(args), ctx);

  std::vector<AVSValue> a(n);
  for (int i = 0; i < n; i++) {
    const AVSValue& v = args[i];
    if (IsFloat16Clip(v))
      a[i] = ToFloat32(v, env);
    else if (v.IsArray()) {
      std::vector<AVSValue> e(v.ArraySize());
      bool changed = false;
      for (int k = 0; k < v.ArraySize(); k++) {
        if (IsFloat16Clip(v[k])) { e[k] = ToFloat32(v[k], env); changed = true; }
        else e[k] = v[k];
      }
      a[i] = changed ? AVSValue(e.data(), (int)e.size()) : v;
    }
    else
      a[i] = v;
  }
  if (fmt_half) // the function makes the 32 bit float twin
    a[fmt_index] = GetPixelTypeName((fmt_pixel_type & ~VideoInfo::CS_Sample_Bits_Mask) | VideoInfo::CS_Sample_Bits_32);

  AVSValue result = apply(f, AVSValue(a.data(), n), ctx);

  if (info.mode == Float16WrapMode::PreOnly || !result.IsClip())
    return result;
  // back to 16 bit float: when asked by the output format, else when a 16 bit float input gave a 32 bit float result
  const bool narrow = fmt_given ? fmt_half : any_half;
  if (narrow) {
    const VideoInfo& vi = result.AsClip()->GetVideoInfo();
    if (vi.IsPlanar() && vi.BitsPerComponent() == 32) {
      AVSValue b[2] = { result, AVSValue(16.0) };
      result = env->Invoke("ConvertBits", AVSValue(b, 2));
    }
  }
  return result;
}
