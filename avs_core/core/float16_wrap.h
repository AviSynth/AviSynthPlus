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
  Float16WrapMode mode;
  // the output format parameter (Expr format, Overlay output, Show* and Version pixel_type), or nullptr.
  // A 16 bit float format there is given to the function as its 32 bit float twin, the result is rounded to
  // 16 bit float. A 32 bit float or integer format there: the result stays as asked.
  const char* format_param;
};

// The mode of a function: None for anything that is not a built-in function (in avisynth.cpp, next to the
// built-in function tables).
Float16WrapInfo GetBuiltinFloat16WrapInfo(const Function* f);

// Applies f (by apply, which takes the argument array by value) with the 16 bit float wrap when needed.
// args: the full argument array (named arguments at their positions).
AVSValue ApplyWithFloat16Wrap(const Function* f, AVSValue&& args, IScriptEnvironment* env,
  AVSValue (*apply)(const Function* f, AVSValue&& args, void* ctx), void* ctx);

#endif // __AVS_FLOAT16_WRAP_H__
