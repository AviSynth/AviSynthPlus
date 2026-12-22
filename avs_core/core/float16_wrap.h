// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// 16 bit float (half) for built-in functions without 16 bit float code: the central float32 wrap.
// When a built-in function gets a 16 bit float clip, its 16 bit float clip arguments are converted to 32 bit float
// (exact), the function runs on 32 bit float, and a 32 bit float clip result is rounded to 16 bit float.
// The result equals the function's 32 bit float result rounded once, the same a native 16 bit float version
// computing in float gives (see distrib/docs/float16_plan.md: D9, D12).
// Only built-in functions (the core's tables); plugins and script functions get the clip as it is.
// Called before the function's Create: in FilterConstructor::InstantiateFilter and in the runtime branch of
// ScriptEnvironment::Invoke_ (calls from GetFrame, e.g. AverageLuma inside ScriptClip).

#ifndef __AVS_FLOAT16_WRAP_H__
#define __AVS_FLOAT16_WRAP_H__

#include <avisynth.h>
#include "function.h"

enum class Float16WrapMode {
  None,    // native 16 bit float code, only moves bytes, or does not read pixels (property functions)
  Wrap,    // inputs to 32 bit float, a 32 bit float clip result back to 16 bit float
  PreOnly  // inputs to 32 bit float only: the result is not a 16 bit float clip (e.g. AverageLuma)
};

struct Float16WrapInfo {
  // Output format parameters are not caught: functions with one (Expr, Overlay, Show*, Version, ColorBars,
  // BlankClip, the plane filters) read their 16 bit float format themselves and are not wrapped.
  Float16WrapMode mode;
};

// The mode of a function: None for anything that is not a built-in function (in avisynth.cpp, next to the
// built-in function tables).
Float16WrapInfo GetBuiltinFloat16WrapInfo(const Function* f);

// True when f has no 16 bit float code and gets a 16 bit float clip. Else call f directly, not through
// ApplyWithFloat16Wrap: script functions nest, its stack frame would be there at every level.
// args: the full argument array (named arguments at their positions).
bool NeedsFloat16Wrap(const Function* f, const AVSValue& args);

// Applies f (by apply, which takes the argument array by value) with the 16 bit float wrap.
AVSValue ApplyWithFloat16Wrap(const Function* f, const AVSValue& args, IScriptEnvironment* env,
  AVSValue (*apply)(const Function* f, AVSValue&& args, void* ctx), void* ctx);

#endif // __AVS_FLOAT16_WRAP_H__
