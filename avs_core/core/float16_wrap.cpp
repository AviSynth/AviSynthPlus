// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

#include "float16_wrap.h"
#include "internal.h"
#include <vector>

static bool IsFloat16Clip(const AVSValue& v)
{
  return v.IsClip() && v.AsClip()->GetVideoInfo().IsFloat16();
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
  if (!any_half)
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

  AVSValue result = apply(f, AVSValue(a.data(), n), ctx);

  if (info.mode == Float16WrapMode::PreOnly || !result.IsClip())
    return result;
  // back to 16 bit float: a 16 bit float input gave a 32 bit float result
  const VideoInfo& vi = result.AsClip()->GetVideoInfo();
  if (vi.IsPlanar() && vi.BitsPerComponent() == 32) {
    AVSValue b[2] = { result, AVSValue(16.0) };
    result = env->Invoke("ConvertBits", AVSValue(b, 2));
  }
  return result;
}
