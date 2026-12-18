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


#include "script.h"
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <cfloat>
#include <climits>
#include <cmath>
#include <vector>
#include <fstream>
#include <memory>
#include <limits>
#include <bitset>

#ifdef AVS_WINDOWS
#include <io.h>
#include <avs/win.h>
#else
#include <avs/posix.h>
#include "os/win32_string_compat.h"
#include <dirent.h>
#endif

#include <avs/filesystem.h>
#include <avs/minmax.h>
#include <new>
#include "../internal.h"
#include "../Prefetcher.h"
#include "../InternalEnvironment.h"
#include "../strings.h"
#include <map>
#include <string>
#include <utility>
#define __STDC_FORMAT_MACROS
#include <inttypes.h>
#include <algorithm>
#include <cstring>
#include <cctype>

#ifndef MINGW_HAS_SECURE_API
#define sprintf_s sprintf
#endif



/********************************************************************
***** Declare index of new filters for Avisynth's filter engine *****
********************************************************************/


extern const AVSFunction Script_functions[] = {
  { "muldiv",   BUILTIN_FUNC_PREFIX, "iii", Muldiv },

  { "floor",    BUILTIN_FUNC_PREFIX, "f", Floor },
  { "ceil",     BUILTIN_FUNC_PREFIX, "f", Ceil },
  { "round",    BUILTIN_FUNC_PREFIX, "f", Round },

  { "acos",     BUILTIN_FUNC_PREFIX, "f", Acos },
  { "asin",     BUILTIN_FUNC_PREFIX, "f", Asin },
  { "atan",     BUILTIN_FUNC_PREFIX, "f", Atan },
  { "atan2",    BUILTIN_FUNC_PREFIX, "ff", Atan2 },
  { "cos",      BUILTIN_FUNC_PREFIX, "f", Cos },
  { "cosh",     BUILTIN_FUNC_PREFIX, "f", Cosh },
  { "exp",      BUILTIN_FUNC_PREFIX, "f", Exp },
  { "fmod",     BUILTIN_FUNC_PREFIX, "ff", Fmod },
  { "log",      BUILTIN_FUNC_PREFIX, "f", Log },
  { "log10",    BUILTIN_FUNC_PREFIX, "f", Log10 },
  { "pow",      BUILTIN_FUNC_PREFIX, "ff", Pow },
  { "sin",      BUILTIN_FUNC_PREFIX, "f", Sin },
  { "sinh",     BUILTIN_FUNC_PREFIX, "f", Sinh },
  { "tan",      BUILTIN_FUNC_PREFIX, "f", Tan },
  { "tanh",     BUILTIN_FUNC_PREFIX, "f", Tanh },
  { "sqrt",     BUILTIN_FUNC_PREFIX, "f", Sqrt },


  { "abs",      BUILTIN_FUNC_PREFIX, "i", Abs },
  { "abs",      BUILTIN_FUNC_PREFIX, "f", FAbs },
  { "pi",       BUILTIN_FUNC_PREFIX, "", Pi },
#ifdef OPT_ScriptFunctionTau
  { "tau",      BUILTIN_FUNC_PREFIX, "", Tau },
#endif
  { "sign",     BUILTIN_FUNC_PREFIX, "f",Sign},

  { "bitand",   BUILTIN_FUNC_PREFIX, "ii",BitAnd},
  { "bitnot",   BUILTIN_FUNC_PREFIX, "i",BitNot},
  { "bitor",    BUILTIN_FUNC_PREFIX, "ii",BitOr},
  { "bitxor",   BUILTIN_FUNC_PREFIX, "ii",BitXor},
  // v11
  { "bitand64",   BUILTIN_FUNC_PREFIX, "ii",BitAnd64},
  { "bitnot64",   BUILTIN_FUNC_PREFIX, "i",BitNot64},
  { "bitor64",    BUILTIN_FUNC_PREFIX, "ii",BitOr64},
  { "bitxor64",   BUILTIN_FUNC_PREFIX, "ii",BitXor64},

  { "bitlshift",  BUILTIN_FUNC_PREFIX, "ii",BitLShift},
  { "bitlshiftl", BUILTIN_FUNC_PREFIX, "ii",BitLShift},
  { "bitlshifta", BUILTIN_FUNC_PREFIX, "ii",BitLShift},
  { "bitlshiftu", BUILTIN_FUNC_PREFIX, "ii",BitLShift},
  { "bitlshifts", BUILTIN_FUNC_PREFIX, "ii",BitLShift},
  { "bitshl",     BUILTIN_FUNC_PREFIX, "ii",BitLShift},
  { "bitsal",     BUILTIN_FUNC_PREFIX, "ii",BitLShift},
  // v11 omg under how many names do the same?! keep only two
  { "bitshl64",     BUILTIN_FUNC_PREFIX, "ii",BitLShift64},
  { "bitsal64",     BUILTIN_FUNC_PREFIX, "ii",BitLShift64},

  { "bitrshiftl", BUILTIN_FUNC_PREFIX, "ii",BitRShiftL},
  { "bitrshifta", BUILTIN_FUNC_PREFIX, "ii",BitRShiftA},
  { "bitrshiftu", BUILTIN_FUNC_PREFIX, "ii",BitRShiftL},
  { "bitrshifts", BUILTIN_FUNC_PREFIX, "ii",BitRShiftA},
  { "bitshr",     BUILTIN_FUNC_PREFIX, "ii",BitRShiftL},
  { "bitsar",     BUILTIN_FUNC_PREFIX, "ii",BitRShiftA},
  // v11
  { "bitshr64",     BUILTIN_FUNC_PREFIX, "ii",BitRShift64L},
  { "bitsar64",     BUILTIN_FUNC_PREFIX, "ii",BitRShift64A},

  { "bitlrotate", BUILTIN_FUNC_PREFIX, "ii",BitRotateL},
  { "bitrrotate", BUILTIN_FUNC_PREFIX, "ii",BitRotateR},
  { "bitrol",     BUILTIN_FUNC_PREFIX, "ii",BitRotateL},
  { "bitror",     BUILTIN_FUNC_PREFIX, "ii",BitRotateR},
  // v11
  { "bitrol64",     BUILTIN_FUNC_PREFIX, "ii",BitRotate64L},
  { "bitror64",     BUILTIN_FUNC_PREFIX, "ii",BitRotate64R},

  { "bitchg",    BUILTIN_FUNC_PREFIX, "ii",BitChg},
  { "bitchange", BUILTIN_FUNC_PREFIX, "ii",BitChg},
  { "bitclr",    BUILTIN_FUNC_PREFIX, "ii",BitClr},
  { "bitclear",  BUILTIN_FUNC_PREFIX, "ii",BitClr},
  { "bitset",    BUILTIN_FUNC_PREFIX, "ii",BitSet},
  { "bittst",    BUILTIN_FUNC_PREFIX, "ii",BitTst},
  { "bittest",   BUILTIN_FUNC_PREFIX, "ii",BitTst},
  { "bitsetcount", BUILTIN_FUNC_PREFIX, "i+",BitSetCount }, // avs+ 180221
  // v11
  { "bitchg64",    BUILTIN_FUNC_PREFIX, "ii",BitChg64},
  { "bitclr64",    BUILTIN_FUNC_PREFIX, "ii",BitClr64},
  { "bitset64",    BUILTIN_FUNC_PREFIX, "ii",BitSet64},
  { "bittst64",    BUILTIN_FUNC_PREFIX, "ii",BitTst64},
  { "bitsetcount64", BUILTIN_FUNC_PREFIX, "i+",BitSetCount64 },

  { "lcase",    BUILTIN_FUNC_PREFIX, "s",LCase},
  { "ucase",    BUILTIN_FUNC_PREFIX, "s",UCase},
  { "strlen",   BUILTIN_FUNC_PREFIX, "s",StrLen},
  { "revstr",   BUILTIN_FUNC_PREFIX, "s",RevStr},
  { "leftstr",  BUILTIN_FUNC_PREFIX, "si",LeftStr},
  { "midstr",   BUILTIN_FUNC_PREFIX, "si[length]i",MidStr},
  { "rightstr", BUILTIN_FUNC_PREFIX, "si",RightStr},
  { "findstr",  BUILTIN_FUNC_PREFIX, "ss",FindStr},
  { "fillstr",  BUILTIN_FUNC_PREFIX, "i[]s",FillStr},
  { "replacestr", BUILTIN_FUNC_PREFIX, "sss[sig]b",ReplaceStr}, // avs+ 161230, case 180222
  { "trimall",  BUILTIN_FUNC_PREFIX, "s",TrimAll }, // avs+ 180225 diff name of clip-function Trim
  { "trimleft", BUILTIN_FUNC_PREFIX, "s",TrimLeft }, // avs+ 180225
  { "trimright", BUILTIN_FUNC_PREFIX, "s",TrimRight }, // avs+ 180225

  { "strcmp",   BUILTIN_FUNC_PREFIX, "ss",StrCmp},
  { "strcmpi",  BUILTIN_FUNC_PREFIX, "ss",StrCmpi},

  { "rand",     BUILTIN_FUNC_PREFIX, "[max]i[scale]b[seed]b", Rand },

  { "Select",   BUILTIN_FUNC_PREFIX, "i.+", Select },

  { "nop",      BUILTIN_FUNC_PREFIX, "", NOP },
  { "undefined",BUILTIN_FUNC_PREFIX, "", Undefined },

  { "width",      BUILTIN_FUNC_PREFIX, "c", Width },
  { "height",     BUILTIN_FUNC_PREFIX, "c", Height },
  { "framecount", BUILTIN_FUNC_PREFIX, "c", FrameCount },
  { "framerate",  BUILTIN_FUNC_PREFIX, "c", FrameRate },
  { "frameratenumerator",   BUILTIN_FUNC_PREFIX, "c", FrameRateNumerator },
  { "frameratedenominator", BUILTIN_FUNC_PREFIX, "c", FrameRateDenominator },
  { "audiorate",     BUILTIN_FUNC_PREFIX, "c", AudioRate },
  { "audiolength",   BUILTIN_FUNC_PREFIX, "c", AudioLength },  // v11: returns real int64
  { "audiolengthlo", BUILTIN_FUNC_PREFIX, "c[]i", AudioLengthLo }, // audiolength%i
  { "audiolengthhi", BUILTIN_FUNC_PREFIX, "c[]i", AudioLengthHi }, // audiolength/i
  { "audiolengths",  BUILTIN_FUNC_PREFIX, "c", AudioLengthS }, // as a string
  { "audiolengthf",  BUILTIN_FUNC_PREFIX, "c", AudioLengthF }, // at least this will give an order of the size
  { "audioduration", BUILTIN_FUNC_PREFIX, "c", AudioDuration }, // In seconds
  { "audiochannels", BUILTIN_FUNC_PREFIX, "c", AudioChannels },
  { "audiobits",     BUILTIN_FUNC_PREFIX, "c", AudioBits },
  { "IsAudioFloat",  BUILTIN_FUNC_PREFIX, "c", IsAudioFloat },
  { "IsAudioInt",    BUILTIN_FUNC_PREFIX, "c", IsAudioInt },

  { "IsChannelMaskKnown",  BUILTIN_FUNC_PREFIX, "c", IsChannelMaskKnown },
  { "GetChannelMask",  BUILTIN_FUNC_PREFIX, "c", GetChannelMask }, // SetChannelMask: see in audio.cpp

  { "IsRGB",    BUILTIN_FUNC_PREFIX, "c", IsRGB },
  { "IsYUY2",   BUILTIN_FUNC_PREFIX, "c", IsYUY2 },
  { "IsYUV",    BUILTIN_FUNC_PREFIX, "c", IsYUV },
  { "IsY8",     BUILTIN_FUNC_PREFIX, "c", IsY8 },
  { "IsYV12",   BUILTIN_FUNC_PREFIX, "c", IsYV12 },
  { "IsYV16",   BUILTIN_FUNC_PREFIX, "c", IsYV16 },
  { "IsYV24",   BUILTIN_FUNC_PREFIX, "c", IsYV24 },
  { "IsYV411",  BUILTIN_FUNC_PREFIX, "c", IsYV411 },
  { "IsPlanar", BUILTIN_FUNC_PREFIX, "c", IsPlanar },
  { "IsInterleaved", BUILTIN_FUNC_PREFIX, "c", IsInterleaved },
  { "IsRGB24",       BUILTIN_FUNC_PREFIX, "c", IsRGB24 },
  { "IsRGB32",       BUILTIN_FUNC_PREFIX, "c", IsRGB32 },
  { "IsFieldBased",  BUILTIN_FUNC_PREFIX, "c", IsFieldBased },
  { "IsFrameBased",  BUILTIN_FUNC_PREFIX, "c", IsFrameBased },
  { "GetParity", BUILTIN_FUNC_PREFIX, "c[n]i", GetParity },
  { "String",    BUILTIN_FUNC_PREFIX, ".[]s", String },
  { "Hex",       BUILTIN_FUNC_PREFIX, "i[width]i", Hex }, // avs+ 20180222 new width parameter
  { "Hex64",     BUILTIN_FUNC_PREFIX, "i[width]i", Hex64 }, // 3.7.6
  { "Func",    BUILTIN_FUNC_PREFIX, "n", Func },
  { "Format",  BUILTIN_FUNC_PREFIX, "s.*", FormatString },

  { "IsBool",   BUILTIN_FUNC_PREFIX, ".", IsBool },
  { "IsInt",    BUILTIN_FUNC_PREFIX, ".", IsInt },
  { "IsLongStrict",   BUILTIN_FUNC_PREFIX, ".", IsLongStrict }, // v11
  { "IsFloat",  BUILTIN_FUNC_PREFIX, ".", IsFloat },
  { "IsFloatFStrict", BUILTIN_FUNC_PREFIX, ".", IsFloatfStrict }, // v11
  { "IsString", BUILTIN_FUNC_PREFIX, ".", IsString },
  { "IsClip",   BUILTIN_FUNC_PREFIX, ".", IsClip },
  { "IsFunction", BUILTIN_FUNC_PREFIX, ".", IsFunction },
  { "Defined",  BUILTIN_FUNC_PREFIX, ".", Defined },
  { "TypeName",  BUILTIN_FUNC_PREFIX, ".", TypeName },

  { "Default",  BUILTIN_FUNC_PREFIX, "..", Default },

  { "Eval",   BUILTIN_FUNC_PREFIX, "s[name]s", Eval },
  { "Eval",   BUILTIN_FUNC_PREFIX, "cs[name]s", EvalOop },
  { "Apply",  BUILTIN_FUNC_PREFIX, "s.*", Apply },
  { "Import", BUILTIN_FUNC_PREFIX, "s+[utf8]b", Import },

  // overloads here: the main form is registered last, for $Plugin!<name>!Param$ (hosts); they do not overlap
  { "Assert", BUILTIN_FUNC_PREFIX, "s", AssertEval },
  { "Assert", BUILTIN_FUNC_PREFIX, "b[message]s", Assert },

  { "SetMemoryMax", BUILTIN_FUNC_PREFIX, "[]i[type]i[index]i", SetMemoryMax }, // Neo
  { "SetWorkingDir", BUILTIN_FUNC_PREFIX, "s[utf8]b", SetWorkingDir },
  { "Exist",         BUILTIN_FUNC_PREFIX, "s[utf8]b", Exist },

  { "Chr",    BUILTIN_FUNC_PREFIX, "i", AVSChr },
  { "Ord",    BUILTIN_FUNC_PREFIX, "s", AVSOrd },
  { "Time",   BUILTIN_FUNC_PREFIX, "s", AVSTime },
  { "Spline", BUILTIN_FUNC_PREFIX, "[x]ff+[cubic]b", Spline },

  // parameter is 'f' which cover any integer or float numbers
  { "int",   BUILTIN_FUNC_PREFIX, "f", Int },
  { "frac",  BUILTIN_FUNC_PREFIX, "f", Frac },
  { "float", BUILTIN_FUNC_PREFIX, "f", Float },
  { "inti",  BUILTIN_FUNC_PREFIX, "f", IntI }, // v11
  { "long",  BUILTIN_FUNC_PREFIX, "f", Long }, // v11
  { "floatf", BUILTIN_FUNC_PREFIX, "f", Floatf }, // v11
  { "double", BUILTIN_FUNC_PREFIX, "f", Double }, // v11

  { "value",    BUILTIN_FUNC_PREFIX, "s",Value},
  { "hexvalue", BUILTIN_FUNC_PREFIX, "s[pos]i",HexValue}, // avs+ 20180222 new pos parameter
  { "hexvalue64", BUILTIN_FUNC_PREFIX, "s[pos]i",HexValue64 }, // v11

  { "VersionNumber", BUILTIN_FUNC_PREFIX, "", VersionNumber },
  { "VersionString", BUILTIN_FUNC_PREFIX, "", VersionString },
  { "IsVersionOrGreater", BUILTIN_FUNC_PREFIX, "[majorversion]i[minorVersion]i[bugfixVersion]i", IsVersionOrGreater },

  { "HasVideo", BUILTIN_FUNC_PREFIX, "c", HasVideo },
  { "HasAudio", BUILTIN_FUNC_PREFIX, "c", HasAudio },

  { "Min", BUILTIN_FUNC_PREFIX, "f+", AvsMin },
  { "Max", BUILTIN_FUNC_PREFIX, "f+", AvsMax },

  { "ScriptName", BUILTIN_FUNC_PREFIX, "", ScriptName },
  { "ScriptFile", BUILTIN_FUNC_PREFIX, "", ScriptFile },
  { "ScriptDir",  BUILTIN_FUNC_PREFIX, "", ScriptDir  },
  { "ScriptNameUtf8", BUILTIN_FUNC_PREFIX, "", ScriptNameUtf8 },
  { "ScriptFileUtf8", BUILTIN_FUNC_PREFIX, "", ScriptFileUtf8 },
  { "ScriptDirUtf8",  BUILTIN_FUNC_PREFIX, "", ScriptDirUtf8 },

  { "PixelType",  BUILTIN_FUNC_PREFIX, "c", PixelType  },

  { "AddAutoloadDir",     BUILTIN_FUNC_PREFIX, "s[toFront]b[utf8]b", AddAutoloadDir  },
  { "ClearAutoloadDirs",  BUILTIN_FUNC_PREFIX, "", ClearAutoloadDirs  },
  { "ListAutoloadDirs",   BUILTIN_FUNC_PREFIX, "[utf8]b", ListAutoloadDirs },
  { "ListAutoloadedFunctions", BUILTIN_FUNC_PREFIX, "[utf8]b", ListAutoloadedFunctions },
  { "AutoloadPlugins",    BUILTIN_FUNC_PREFIX, "", AutoloadPlugins  },
  { "FunctionExists",     BUILTIN_FUNC_PREFIX, "s", FunctionExists  },
  { "InternalFunctionExists", BUILTIN_FUNC_PREFIX, "s", InternalFunctionExists  },

  { "SetFilterMTMode",  BUILTIN_FUNC_PREFIX, "si[force]b", SetFilterMTMode  },
  { "Prefetch",         BUILTIN_FUNC_PREFIX, "c[threads]i[frames]i", Prefetcher::Create },
  { "SetLogParams",     BUILTIN_FUNC_PREFIX, "[target]s[level]i[utf8]b", SetLogParams },
  { "LogMsg",           BUILTIN_FUNC_PREFIX, "si", LogMsg },
  { "SetCacheMode",     BUILTIN_FUNC_PREFIX, "[mode]i", SetCacheMode }, // Neo
  { "SetDeviceOpt",     BUILTIN_FUNC_PREFIX, "[opt]i[val]i", SetDeviceOpt }, // Neo
  { "SetMaxCPU",        BUILTIN_FUNC_PREFIX, "s", SetMaxCPU }, // 20200331
  { "SetFilterProp",   BUILTIN_FUNC_PREFIX, "ss.s.[mode]i", SetFilterProp }, // conditional: when param==match, inject key=value
  { "SetFilterProp",   BUILTIN_FUNC_PREFIX, "ss.[mode]i",   SetFilterProp }, // any type (int/float/bool/string/fn/undef); clip rejected in body
  { "GetFilterProps",        BUILTIN_FUNC_PREFIX, "", GetFilterProps },
  { "SetFilterPropPassthrough", BUILTIN_FUNC_PREFIX, "s", SetFilterPropPassthrough },

  { "IsY",       BUILTIN_FUNC_PREFIX, "c", IsY },
  { "Is420",     BUILTIN_FUNC_PREFIX, "c", Is420 },
  { "Is422",     BUILTIN_FUNC_PREFIX, "c", Is422 },
  { "Is444",     BUILTIN_FUNC_PREFIX, "c", Is444 },
  { "IsRGB48",       BUILTIN_FUNC_PREFIX, "c", IsRGB48 },
  { "IsRGB64",       BUILTIN_FUNC_PREFIX, "c", IsRGB64 },
  { "ComponentSize", BUILTIN_FUNC_PREFIX, "c", ComponentSize },
  { "BitsPerComponent", BUILTIN_FUNC_PREFIX, "c", BitsPerComponent },
  { "IsYUVA",       BUILTIN_FUNC_PREFIX, "c", IsYUVA },
  { "IsPlanarRGB",  BUILTIN_FUNC_PREFIX, "c", IsPlanarRGB },
  { "IsPlanarRGBA", BUILTIN_FUNC_PREFIX, "c", IsPlanarRGBA },
  { "ColorSpaceNameToPixelType",  BUILTIN_FUNC_PREFIX, "s", ColorSpaceNameToPixelType },
  { "NumComponents", BUILTIN_FUNC_PREFIX, "c", NumComponents }, // r2348+
  { "HasAlpha", BUILTIN_FUNC_PREFIX, "c", HasAlpha }, // r2348+
  { "IsPackedRGB", BUILTIN_FUNC_PREFIX, "c", IsPackedRGB }, // r2348+
  { "IsVideoFloat", BUILTIN_FUNC_PREFIX, "c", IsVideoFloat }, // r2435+

  { "GetProcessInfo", BUILTIN_FUNC_PREFIX, "[type]i", GetProcessInfo }, // 170526-
#ifdef AVS_WINDOWS
  { "StrToUtf8", BUILTIN_FUNC_PREFIX, "s", StrToUtf8 }, // 170601-
  { "StrFromUtf8", BUILTIN_FUNC_PREFIX, "s", StrFromUtf8 }, // 170601-
#endif

  { "IsFloatUvZeroBased", BUILTIN_FUNC_PREFIX, "", IsFloatUvZeroBased }, // 180516-
  { "BuildPixelType", BUILTIN_FUNC_PREFIX, "[family]s[bits].[chroma]i[compat]b[oldnames]b[sample_clip]c", BuildPixelType }, // 180517-; bits: 16.0 = 16 bit float (V15)
  { "VarExist", BUILTIN_FUNC_PREFIX, "s", VarExist }, // 180606-


    // Creates script array from zero or more anything.
    // Direct array constant syntax e.g. x = [arg1,arg2,...] is translated to x = Array(arg1,arg2,...)
  { "Array", BUILTIN_FUNC_PREFIX, ".*", ArrayCreate },
  { "IsArray",   BUILTIN_FUNC_PREFIX, ".", IsArray },
    // dictionary type array indexing
  { "ArrayGet",  BUILTIN_FUNC_PREFIX, ".s", ArrayGet },
    // classic array indexing background helper: e.g. a[3,4] -> ArrayGet(a, [2,3])
  { "ArrayGet",  BUILTIN_FUNC_PREFIX, ".i+", ArrayGet }, // .+i+ syntax is not possible.
    // mixed: a["channels", "FR", 1], each string is a key lookup at its level (3.7.7)
  { "ArrayGet",  BUILTIN_FUNC_PREFIX, "..+", ArrayGet },
    // dictionary type array key -> index lookup, -1 if not found
  { "ArrayIndexOf", BUILTIN_FUNC_PREFIX, ".s", ArrayIndexOf },
    // length can be zero
  { "ArraySize", BUILTIN_FUNC_PREFIX, ".", ArraySize },
    // Insert/Add/Replace can share the same logic
  { "ArrayIns",  BUILTIN_FUNC_PREFIX, "..i+", ArrayIns, (void*)0 },
  { "ArrayAdd",  BUILTIN_FUNC_PREFIX, "..i*", ArrayIns, (void*)1 },
  // dictionary type array key set: smart replace-on-exist / append-on-missing [key, value]
  { "ArraySet",  BUILTIN_FUNC_PREFIX, "..s", ArraySetByKey, (void*)0 },
  { "ArraySet",  BUILTIN_FUNC_PREFIX, "..i+", ArrayIns, (void*)2 },
  // dictionary type array key delete
  { "ArrayDel",  BUILTIN_FUNC_PREFIX, ".s", ArraySetByKey, (void*)1 },
  { "ArrayDel",  BUILTIN_FUNC_PREFIX, ".i+", ArrayIns, (void*)3 },
  { "ArraySort",  BUILTIN_FUNC_PREFIX, ".", ArraySort, (void*)0 },

  /*
  { "IsArrayOf", BUILTIN_FUNC_PREFIX, ".s", IsArrayOf },
  */

  { "Is440",  BUILTIN_FUNC_PREFIX, "c", Is440 },
  { "IsYA",   BUILTIN_FUNC_PREFIX, "c", IsYA },
  { "Is410",  BUILTIN_FUNC_PREFIX, "c", Is410 },
  { "Is411",  BUILTIN_FUNC_PREFIX, "c", Is411 },
  { "IsFloat16", BUILTIN_FUNC_PREFIX, "c", IsFloat16 }, // V15
  { "IsFloatSample", BUILTIN_FUNC_PREFIX, "c", IsFloatSample }, // V15

  { 0 }
};


/**********************************
 *******   Script Function   ******
 *********************************/

ScriptFunction::ScriptFunction( const PExpression& _body, const bool* _param_floats,
                                const char** _param_names, int param_count )
  : body(_body)
{
  param_floats = new bool[param_count];
  memcpy(param_floats, _param_floats, param_count * sizeof(const bool));

  param_names = new const char* [param_count];
  memcpy(param_names, _param_names, param_count * sizeof(const char*));
}

AVSValue ScriptFunction::Execute(AVSValue args, void* user_data, IScriptEnvironment* env)
{
  ScriptFunction* self = (ScriptFunction*)user_data;
  env->PushContext();
  // args is this call's own copy: the values are moved into the parameter variables
  if (!args.IsArray())
    args = AVSValue(&args, 1); // (always an array from Invoke_; args[i] of a single value is the value)
  AVSValue* argv = args.ArrayDataMutable();
  for (int i=0; i<args.ArraySize(); ++i) {
    // Same as in ScriptFunction::Execute and AVSValue FunctionInstance::Execute

    // int/long args passed to float parameters are converted to 64 bit double.
    // Not to 32 bit float: then arithmetic between two such parameters would be done in float.
    if (self->param_floats[i] && argv[i].IsInt())
      argv[i] = AVSValue((double)argv[i].AsLong());
    static_cast<InternalEnvironment*>(env)->SetVarMove(self->param_names[i], argv[i], false);
  }

  AVSValue result;
  try {
    result = self->body->Evaluate(env);
  }
  catch (...) {
    env->PopContext();
    throw;
  }

  env->PopContext();
  return result;
}

void ScriptFunction::Delete(void* self, IScriptEnvironment*)
{
  delete (ScriptFunction*)self;
}

/***********************************
 *******   Helper Functions   ******
 **********************************/

#ifdef AVS_WINDOWS

std::wstring CWDChanger::GetCurrentWorkingDirectory() {
  DWORD length = GetCurrentDirectoryW(0, nullptr);
  if (length == 0) return {};

  std::wstring buffer(length, L'\0');
  if (GetCurrentDirectoryW(length, &buffer[0]) == 0) return {};

  // Remove trailing null character if present
  if (!buffer.empty() && buffer.back() == L'\0') {
    buffer.pop_back();
  }

  return buffer;
}

#else

std::string CWDChanger::GetCurrentWorkingDirectory() {
  char buffer[PATH_MAX]; // FILENAME_MAX can be smaller (e.g. 256 on Haiku)
  if (getcwd(buffer, sizeof(buffer)) == nullptr) return {};

  return std::string(buffer);
}

#endif


#ifdef AVS_WINDOWS
void CWDChanger::Init(const wchar_t* new_cwd)
{
  // works in unicode internally
  uint32_t cwdLen = GetCurrentDirectoryW(0, NULL);
  old_working_directory = std::make_unique<wchar_t[]>(cwdLen); // instead of new wchar_t[cwdLen];
  uint32_t save_cwd_success = GetCurrentDirectoryW(cwdLen, old_working_directory.get());
  bool set_cwd_success = SetCurrentDirectoryW(new_cwd);
  restore = (save_cwd_success && set_cwd_success);
}

CWDChanger::CWDChanger(const wchar_t* new_cwd)
{
  Init(new_cwd);
}

// utf8 on Windows as well
CWDChanger::CWDChanger(const char* new_cwd_utf8)
{
  auto new_cwd_w = Utf8ToWideChar(new_cwd_utf8);
  Init(new_cwd_w.get());
}

CWDChanger::~CWDChanger(void)
{
  if (restore)
    SetCurrentDirectoryW(old_working_directory.get());
}

// Wide API: plugin paths may be outside the ANSI code page.
// GetDllDirectory gives an empty string both when none is set and when the host set "" (e.g. ffmpeg, to drop
// the current directory from the DLL search). Restore "" then: NULL (default search order) would undo the
// host's setting, while not restoring would leave the plugin's directory in the search path.
DllDirChanger::DllDirChanger(const wchar_t* new_dir)
{
  DWORD len = GetDllDirectoryW(0, NULL); // with the terminating zero
  old_directory = std::make_unique<wchar_t[]>((size_t)len + 1); // zero filled
  if (len > 0 && GetDllDirectoryW(len, old_directory.get()) >= len)
    old_directory[0] = 0;
  restore = SetDllDirectoryW(new_dir) != 0;
}

DllDirChanger::~DllDirChanger(void)
{
  if (restore)
    SetDllDirectoryW(old_directory.get());
}
#else // copied from AvxSynth
CWDChanger::CWDChanger(const char* new_cwd)
{

  char* path = getcwd(old_working_directory, sizeof(old_working_directory)); // PATH_MAX, not FILENAME_MAX
  bool save_cwd_success = (NULL != path);
  bool set_cwd_success = (0 == chdir(new_cwd));
  restore = (save_cwd_success && set_cwd_success);
}

CWDChanger::~CWDChanger(void)
{
  if (restore) {
    // nothing to do on failure in a destructor; the if only consumes the warn_unused_result value
    if (chdir(old_working_directory) != 0) {}
  }
}
#endif


AVSValue Assert(AVSValue args, void*, IScriptEnvironment* env)
{
  if (!args[0].AsBool())
    env->ThrowError("%s", args[1].Defined() ? args[1].AsString() : "Assert: assertion failed");
  return AVSValue();
}

AVSValue AssertEval(AVSValue args, void*, IScriptEnvironment* env)
{
  const char* pred = args[0].AsString();
  AVSValue eval_args[] = { args[0].AsString(), "asserted expression" };
  AVSValue val = env->Invoke("Eval", AVSValue(eval_args, 2)); // a UTF-8 script's flag stays (inherited)
  if (!val.IsBool())
    env->ThrowError("Assert: expression did not evaluate to true or false: \"%s\"", pred);
  if (!val.AsBool())
    env->ThrowError("Assert: assertion failed: \"%s\"", pred);
  return AVSValue();
}

AVSValue Eval(AVSValue args, void*, IScriptEnvironment* env)
{
  const char *filename = args[1].AsString(0);
  if (filename) filename = env->SaveString(filename);
  ScriptParser parser(env, args[0].AsString(), filename);
  PExpression exp = parser.Parse();
  return exp->Evaluate(env);
}

AVSValue Apply(AVSValue args, void*, IScriptEnvironment* env)
{
  return env->Invoke(args[0].AsString(), args[1]);
}

AVSValue EvalOop(AVSValue args, void*, IScriptEnvironment* env)
{
  AVSValue prev_last = env->GetVarDef("last");  // Store previous last
  env->SetVar("last", args[0]);              // Set implicit last

  AVSValue result;
  try {
    result = Eval(AVSValue(&args[1], 2), 0, env);
  }
  catch(...) {
    env->SetVar("last", prev_last);          // Restore implicit last
    throw;
  }
  env->SetVar("last", prev_last);            // Restore implicit last
  return result;
}

// Import: a UTF-8 BOM is fine (Eval skips it and treats the script as UTF-8); UTF-16 and UTF-32
// files are refused with a hint (they would stop at the first zero byte or fail in the tokenizer).
static void CheckScriptEncoding(const char* data, size_t size, const char* script_name, IScriptEnvironment* env)
{
  const unsigned char* q = reinterpret_cast<const unsigned char*>(data);
  const bool utf32 = size >= 4 &&
    ((q[0] == 0xFF && q[1] == 0xFE && q[2] == 0 && q[3] == 0) || (q[0] == 0 && q[1] == 0 && q[2] == 0xFE && q[3] == 0xFF));
  const bool utf16 = size >= 2 && ((q[0] == 0xFF && q[1] == 0xFE) || (q[0] == 0xFE && q[1] == 0xFF));
  if (utf32 || utf16)
    env->ThrowError("Import: %s source files are not supported, "
      "re-save the script as UTF-8 (with or without BOM) or ANSI: \"%s\"", utf32 ? "UTF-32" : "UTF-16", script_name);
}

AVSValue Import(AVSValue args, void*, IScriptEnvironment* env)
{
  // called as s+ or s+[Utf8]b
  const bool bHasUTF8param = args.IsArray() && args.ArraySize() == 2 && args[1].IsBool();
  const bool bUtf8 = bHasUTF8param ? args[1].AsBool(false) : false;

  args = args[0];
  AVSValue result;

  InternalEnvironment *envi = static_cast<InternalEnvironment*>(env);
  const bool MainScript = (envi->IncrImportDepth() == 1);

  AVSValue lastScriptName = env->GetVarDef("$ScriptName$");
  AVSValue lastScriptFile = env->GetVarDef("$ScriptFile$");
  AVSValue lastScriptDir  = env->GetVarDef("$ScriptDir$");

  AVSValue lastScriptNameUtf8 = env->GetVarDef("$ScriptNameUtf8$");
  AVSValue lastScriptFileUtf8 = env->GetVarDef("$ScriptFileUtf8$");
  AVSValue lastScriptDirUtf8 = env->GetVarDef("$ScriptDirUtf8$");

  for (int i = 0; i < args.ArraySize(); ++i) {
    const char* script_name = args[i].AsString();

#ifdef AVS_WINDOWS
    /* Linux, macOS, pretty much every OS aside from Windows uses
       UTF-8 pervasively and by default, making all the Ansi<->Unicode
       stuff we have to specially handle on Windows (which uses UTF-16
       when it does 'Unicode', further complicating things if you don't
       force UTF-8) irrelevant. */

      // Handling utf8 and ansi, working in wchar_t internally
      // filename and path can be full unicode
      // unicode input can come from CAVIFileSynth

    std::unique_ptr<wchar_t[]> full_path_w;
    wchar_t *file_part_w;

    // make wchar_t full path strnig from either ansi or utf8
    auto script_name_w = !bUtf8 ? AnsiToWideChar(script_name) : Utf8ToWideChar(script_name);

    // Long (>MAX_PATH) path support starting in Windows 10, version 1607.
    if (wcschr(script_name_w.get(), '\\') || wcschr(script_name_w.get(), '/')) {
      DWORD len = GetFullPathNameW(script_name_w.get(), 0, NULL, NULL); // buffer size for path + terminating zero
      full_path_w = std::make_unique<wchar_t[]>(len);
      len = GetFullPathNameW(script_name_w.get(), len, full_path_w.get(), &file_part_w);
      if (len == 0) {
        auto script_name_utf8 = WideCharToUtf8(script_name_w.get());
        env->ThrowError("Import: unable to open \"%s\" (path invalid?), error=0x%x", script_name_utf8.get(), GetLastError());
      }
    }
    else {
      DWORD len = SearchPathW(NULL, script_name_w.get(), NULL, 0, NULL, NULL); // buffer size for path + terminating zero
      full_path_w = std::make_unique<wchar_t[]>(len);
      len = SearchPathW(NULL, script_name_w.get(), NULL, len, full_path_w.get(), &file_part_w);
      if (len == 0) {
        auto script_name_utf8 = WideCharToUtf8(script_name_w.get());
        env->ThrowError("Import: unable to locate \"%s\" (try specifying a path), error=0x%x", script_name_utf8.get(), GetLastError());
      }
    }

    // back to 8 bit Ansi and Utf8
    auto full_path = WideCharToAnsi(full_path_w.get());
    auto full_path_utf8 = WideCharToUtf8(full_path_w.get());
    auto file_part = WideCharToAnsi(file_part_w);
    auto file_part_utf8 = WideCharToUtf8(file_part_w);
    size_t dir_part_len = wcslen(full_path_w.get()) - wcslen(file_part_w);
    auto dir_part = WideCharToAnsi_maxn(full_path_w.get(), dir_part_len);
    auto dir_part_utf8 = WideCharToUtf8_maxn(full_path_w.get(), dir_part_len);

    // supply L"\\\\?\\" if necessary for long file path support: MAX_PATH (260) includes the terminating zero.
    // A UNC path (\\server\share\...) gets \\?\UNC\server\share\...
    std::wstring full_path_ex = std::wstring(full_path_w.get());
    if (full_path_ex.length() >= MAX_PATH && full_path_ex.compare(0, 4, L"\\\\?\\") != 0
      && full_path_ex.compare(0, 4, L"\\\\.\\") != 0) {
      if (full_path_ex.compare(0, 2, L"\\\\") == 0)
        full_path_ex = L"\\\\?\\UNC\\" + full_path_ex.substr(2);
      else
        full_path_ex = L"\\\\?\\" + full_path_ex;
    }

    HANDLE h = ::CreateFileW(full_path_ex.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    if (h == INVALID_HANDLE_VALUE)
      env->ThrowError("Import: couldn't open \"%s\"", full_path.get());

    env->SetGlobalVar("$ScriptName$", env->SaveString(full_path.get()));
    env->SetGlobalVar("$ScriptFile$", env->SaveString(file_part.get()));
    env->SetGlobalVar("$ScriptDir$", env->SaveString(dir_part.get()));
    env->SetGlobalVar("$ScriptNameUtf8$", env->SaveString(full_path_utf8.get()));
    env->SetGlobalVar("$ScriptFileUtf8$", env->SaveString(file_part_utf8.get()));
    env->SetGlobalVar("$ScriptDirUtf8$", env->SaveString(dir_part_utf8.get()));
    if (MainScript)
    {
      env->SetGlobalVar("$MainScriptName$", env->SaveString(full_path.get()));
      env->SetGlobalVar("$MainScriptFile$", env->SaveString(file_part.get()));
      env->SetGlobalVar("$MainScriptDir$", env->SaveString(dir_part.get()));
      env->SetGlobalVar("$MainScriptNameUtf8$", env->SaveString(full_path_utf8.get()));
      env->SetGlobalVar("$MainScriptFileUtf8$", env->SaveString(file_part_utf8.get()));
      env->SetGlobalVar("$MainScriptDirUtf8$", env->SaveString(dir_part_utf8.get()));
    }

    *file_part_w = 0; // trunc full_path_w to dir-only
    CWDChanger change_cwd(full_path_w.get());
    // end of filename parsing / file open things

    DWORD size = GetFileSize(h, NULL);
    std::vector<char> buf(size + 1, 0);
    bool status = ReadFile(h, buf.data(), size, &size, NULL);
    CloseHandle(h);
    if (!status)
      env->ThrowError("Import: unable to read \"%s\"", script_name);

#else // adapted from AvxSynth
    std::string file_part = fs::path(script_name).filename().string();
    std::string full_path = fs::path(script_name).remove_filename();
    std::string dir_part = fs::path(script_name).parent_path();

    FILE* h = fopen(script_name, "r");
    if(NULL == h)
      env->ThrowError("Import: couldn't open \"%s\"", script_name );

    env->SetGlobalVar("$ScriptName$", env->SaveString(script_name));
    env->SetGlobalVar("$ScriptFile$", env->SaveString(file_part.c_str()));
    env->SetGlobalVar("$ScriptDir$", env->SaveString(full_path.c_str()));
    env->SetGlobalVar("$ScriptNameUtf8$", env->SaveString(script_name));
    env->SetGlobalVar("$ScriptFileUtf8$", env->SaveString(file_part.c_str()));
    env->SetGlobalVar("$ScriptDirUtf8$", env->SaveString(full_path.c_str()));
    if (MainScript)
    {
      env->SetGlobalVar("$MainScriptName$", env->SaveString(script_name));
      env->SetGlobalVar("$MainScriptFile$", env->SaveString(file_part.c_str()));
      env->SetGlobalVar("$MainScriptDir$", env->SaveString(full_path.c_str()));
      env->SetGlobalVar("$MainScriptNameUtf8$", env->SaveString(script_name));
      env->SetGlobalVar("$MainScriptFileUtf8$", env->SaveString(file_part.c_str()));
      env->SetGlobalVar("$MainScriptDirUtf8$", env->SaveString(full_path.c_str()));
    }

    //*file_part = 0; // trunc full_path to dir-only
    CWDChanger change_cwd(full_path.c_str());
    // end of filename parsing / file open things

    fseek(h, 0, SEEK_END);
    size_t size = ftell(h);
    fseek(h, 0, SEEK_SET);

    std::vector<char> buf(size + 1, 0);
    if(size != fread(buf.data(), 1, size, h))
      env->ThrowError("Import: unable to read \"%s\"", script_name);

    fclose(h);
#endif

    buf[size] = 0;

    // A UTF-8 BOM marks a UTF-8 script: Eval recognizes and skips it. UTF-16/32 cannot be parsed.
    CheckScriptEncoding(buf.data(), size, script_name, env);

    AVSValue eval_args[] = { buf.data(), script_name };
    {
      // each file is decided by its own BOM, not by the script that imports it
      ScriptUtf8Scope file_scope(false);
      result = env->Invoke("Eval", AVSValue(eval_args, 2));
    }
    //env->ThrowError("Import: test %s size %d\n", buf.data(), (int)size);
  }

  env->SetGlobalVar("$ScriptName$", lastScriptName);
  env->SetGlobalVar("$ScriptFile$", lastScriptFile);
  env->SetGlobalVar("$ScriptDir$",  lastScriptDir);
  env->SetGlobalVar("$ScriptNameUtf8$", lastScriptNameUtf8);
  env->SetGlobalVar("$ScriptFileUtf8$", lastScriptFileUtf8);
  env->SetGlobalVar("$ScriptDirUtf8$", lastScriptDirUtf8);
  envi->DecrImportDepth();

  return result;
}


// In a UTF-8 script (BOM) these return the UTF-8 form, like ScriptNameUtf8() etc.: the script's own strings are
// UTF-8 and its file name parameters get utf8=true, so ScriptDir() + "file.avi" must be UTF-8 as well.
static bool CalledFromUtf8Script(IScriptEnvironment* env)
{
  return static_cast<InternalEnvironment*>(env)->GetScriptUtf8();
}
AVSValue ScriptName(AVSValue args, void*, IScriptEnvironment* env) { return env->GetVarDef(CalledFromUtf8Script(env) ? "$ScriptNameUtf8$" : "$ScriptName$"); }
AVSValue ScriptFile(AVSValue args, void*, IScriptEnvironment* env) { return env->GetVarDef(CalledFromUtf8Script(env) ? "$ScriptFileUtf8$" : "$ScriptFile$"); }
AVSValue ScriptDir (AVSValue args, void*, IScriptEnvironment* env) { return env->GetVarDef(CalledFromUtf8Script(env) ? "$ScriptDirUtf8$" : "$ScriptDir$" ); }
AVSValue ScriptNameUtf8(AVSValue args, void*, IScriptEnvironment* env) { return env->GetVarDef("$ScriptNameUtf8$"); }
AVSValue ScriptFileUtf8(AVSValue args, void*, IScriptEnvironment* env) { return env->GetVarDef("$ScriptFileUtf8$"); }
AVSValue ScriptDirUtf8(AVSValue args, void*, IScriptEnvironment* env) { return env->GetVarDef("$ScriptDirUtf8$"); }
AVSValue SetWorkingDir(AVSValue args, void*, IScriptEnvironment* env)
{
#ifdef AVS_WINDOWS
  // utf8: the folder name is UTF-8 (given true in a UTF-8 script)
  if (args[1].AsBool(false))
    return SetCurrentDirectoryW(Utf8ToWideChar(args[0].AsString()).get()) ? 0 : 1;
#endif
  return env->SetWorkingDir(args[0].AsString());
}

AVSValue Muldiv(AVSValue args, void*, IScriptEnvironment* ) {
  // designed for 32 bits, no change other than read int64 parameters, 
  // though they are caster back immediately to int
  auto result = MulDiv((int)args[0].AsLong(), (int)args[1].AsLong(), (int)args[2].AsLong());
  return (int)result;
}

// Converts an integer valued double to int64; NaN, infinity and values out of the
// 64 bit range are a script error (a plain cast would be undefined behavior).
static int64_t DoubleToInt64(double d, const char* name, IScriptEnvironment* env)
{
  // 2^63 is exact in double, INT64_MAX is not
  if (!(d >= -9223372036854775808.0 && d < 9223372036854775808.0)) // false for NaN as well
    env->ThrowError("%s: the value is out of the 64 bit integer range", name);
  return static_cast<int64_t>(d);
}

// keep the smaller type
static AVSValue IntOrLong(int64_t result)
{
  if (result >= INT_MIN && result <= INT_MAX)
    return (int)result;
  return result;
}

// Rounds half away from zero, exactly. x - trunc(x) is exact, unlike trunc(x + 0.5), which
// gives 1 for 0.49999999999999994 and rounds odd values above 2^52 one up.
// Not std::round: it is not exact either in every runtime (mingw-w64 x64 msvcrt).
static double RoundHalfAway(double x)
{
  const double t = std::trunc(x);
  return std::fabs(x - t) >= 0.5 ? t + std::copysign(1.0, x) : t;
}

// v11: up to int64 range
AVSValue Floor(AVSValue args, void*, IScriptEnvironment* env) {
  if (args[0].IsInt()) return args[0]; // no precision loss through double
  return IntOrLong(DoubleToInt64(std::floor(args[0].AsFloat()), "Floor", env));
}
// v11: up to int64 range
AVSValue Ceil(AVSValue args, void*, IScriptEnvironment* env) {
  if (args[0].IsInt()) return args[0];
  return IntOrLong(DoubleToInt64(std::ceil(args[0].AsFloat()), "Ceil", env));
}
// v11: up to int64 range
AVSValue Round(AVSValue args, void*, IScriptEnvironment* env) {
  if (args[0].IsInt()) return args[0];
  return IntOrLong(DoubleToInt64(RoundHalfAway(args[0].AsFloat()), "Round", env));
}

AVSValue Acos(AVSValue args, void* , IScriptEnvironment* ) { return acos(args[0].AsFloat()); }
AVSValue Asin(AVSValue args, void* , IScriptEnvironment* ) { return asin(args[0].AsFloat()); }
AVSValue Atan(AVSValue args, void* , IScriptEnvironment* ) { return atan(args[0].AsFloat()); }
AVSValue Atan2(AVSValue args, void* , IScriptEnvironment* ) { return atan2(args[0].AsFloat(), args[1].AsFloat()); }
AVSValue Cos(AVSValue args, void* , IScriptEnvironment* ) { return cos(args[0].AsFloat()); }
AVSValue Cosh(AVSValue args, void* , IScriptEnvironment* ) { return cosh(args[0].AsFloat()); }
AVSValue Exp(AVSValue args, void* , IScriptEnvironment* ) { return exp(args[0].AsFloat()); }
AVSValue Fmod(AVSValue args, void* , IScriptEnvironment* ) { return fmod(args[0].AsFloat(), args[1].AsFloat()); }
AVSValue Log(AVSValue args, void* , IScriptEnvironment* ) { return log(args[0].AsFloat()); }
AVSValue Log10(AVSValue args, void* , IScriptEnvironment* ) { return log10(args[0].AsFloat()); }
AVSValue Pow(AVSValue args, void* , IScriptEnvironment* ) { return pow(args[0].AsFloat(),args[1].AsFloat()); }
AVSValue Sin(AVSValue args, void* , IScriptEnvironment* ) { return sin(args[0].AsFloat()); }
AVSValue Sinh(AVSValue args, void* , IScriptEnvironment* ) { return sinh(args[0].AsFloat()); }
AVSValue Tan(AVSValue args, void* , IScriptEnvironment* ) { return tan(args[0].AsFloat()); }
AVSValue Tanh(AVSValue args, void* , IScriptEnvironment* ) { return tanh(args[0].AsFloat()); }
AVSValue Sqrt(AVSValue args, void* , IScriptEnvironment* ) { return sqrt(args[0].AsFloat()); }

// v11: up to int64 range
AVSValue Abs(AVSValue args, void* , IScriptEnvironment* ) { 
  const int64_t v = args[0].AsLong();
  // std::abs(INT64_MIN) is undefined behavior; wraps to INT64_MIN like the - operator
  const int64_t result = v < 0 ? (int64_t)(0 - (uint64_t)v) : v;
  if (result >= INT_MIN && result <= INT_MAX)
    return (int)result;
  return result;
}
AVSValue FAbs(AVSValue args, void* , IScriptEnvironment* ) { return fabs(args[0].AsFloat()); }
AVSValue Pi(AVSValue args, void* , IScriptEnvironment* )  { return 3.14159265358979324; }
#ifdef OPT_ScriptFunctionTau
AVSValue Tau(AVSValue args, void* , IScriptEnvironment* ) { return 6.28318530717958648; }
#endif
AVSValue Sign(AVSValue args, void*, IScriptEnvironment* ) { return args[0].AsFloat()==0 ? 0 : args[0].AsFloat() > 0 ? 1 : -1; }

// v11: These bitwise functions are strictly for 32 bit, if 64 bit versions are implemented they will have different names

AVSValue BitAnd(AVSValue args, void*, IScriptEnvironment* ) { return args[0].AsInt() & args[1].AsInt(); }
AVSValue BitNot(AVSValue args, void*, IScriptEnvironment* ) { return ~args[0].AsInt(); }
AVSValue BitOr(AVSValue args, void*, IScriptEnvironment* )  { return args[0].AsInt() | args[1].AsInt(); }
AVSValue BitXor(AVSValue args, void*, IScriptEnvironment* ) { return args[0].AsInt() ^ args[1].AsInt(); }

AVSValue BitAnd64(AVSValue args, void*, IScriptEnvironment*) { return args[0].AsLong() & args[1].AsLong(); }
AVSValue BitNot64(AVSValue args, void*, IScriptEnvironment*) { return ~args[0].AsLong(); }
AVSValue BitOr64(AVSValue args, void*, IScriptEnvironment*) { return args[0].AsLong() | args[1].AsLong(); }
AVSValue BitXor64(AVSValue args, void*, IScriptEnvironment*) { return args[0].AsLong() ^ args[1].AsLong(); }

// Shift and bit index counts are masked to the bit width (0..31 or 0..63), like x86 does at runtime
// (and like the rotate functions): a count >= the width or negative is undefined behavior in C++.
// Left shifts are done unsigned, a signed left shift into or over the sign bit is undefined behavior as well.
static inline unsigned Mask32(int n) { return unsigned(n) & 31; }
static inline unsigned Mask64(int n) { return unsigned(n) & 63; }

AVSValue BitLShift(AVSValue args, void*, IScriptEnvironment* ) { return int(unsigned(args[0].AsInt()) << Mask32(args[1].AsInt())); }
AVSValue BitRShiftL(AVSValue args, void*, IScriptEnvironment* ) { return int(unsigned(args[0].AsInt()) >> Mask32(args[1].AsInt())); }
AVSValue BitRShiftA(AVSValue args, void*, IScriptEnvironment* ) { return args[0].AsInt() >> Mask32(args[1].AsInt()); }

AVSValue BitLShift64(AVSValue args, void*, IScriptEnvironment*) { return int64_t(uint64_t(args[0].AsLong()) << Mask64(args[1].AsInt())); }
AVSValue BitRShift64L(AVSValue args, void*, IScriptEnvironment*) { return int64_t(uint64_t(args[0].AsLong()) >> Mask64(args[1].AsInt())); }
AVSValue BitRShift64A(AVSValue args, void*, IScriptEnvironment*) { return args[0].AsLong() >> Mask64(args[1].AsInt()); }

static unsigned int a_rol(unsigned int value, int shift) {
  if ((shift &= sizeof(value)*8 - 1) == 0)
      return value;
  return (value << shift) | (value >> (sizeof(value)*8 - shift));
}
static uint64_t a_rol(uint64_t value, int shift) {
  if ((shift &= sizeof(value) * 8 - 1) == 0)
    return value;
  return (value << shift) | (value >> (sizeof(value) * 8 - shift));
}

static unsigned int a_ror(unsigned int value, int shift) {
  if ((shift &= sizeof(value)*8 - 1) == 0)
      return value;
  return (value >> shift) | (value << (sizeof(value)*8 - shift));
}
static uint64_t a_ror(uint64_t value, int shift) {
  if ((shift &= sizeof(value) * 8 - 1) == 0)
    return value;
  return (value >> shift) | (value << (sizeof(value) * 8 - shift));
}

// bit index masked like the shift counts
static int a_btc(int value, int bit) {
  return int(unsigned(value) ^ (1u << Mask32(bit)));
}
static int64_t a_btc(int64_t value, int bit) {
  return int64_t(uint64_t(value) ^ (uint64_t(1) << Mask64(bit)));
}

static int a_btr(int value, int bit) {
  return int(unsigned(value) & ~(1u << Mask32(bit)));
}
static int64_t a_btr(int64_t value, int bit) {
  return int64_t(uint64_t(value) & ~(uint64_t(1) << Mask64(bit)));
}

static int a_bts(int value, int bit) {
  return int(unsigned(value) | (1u << Mask32(bit)));
}
static int64_t a_bts(int64_t value, int bit) {
  return int64_t(uint64_t(value) | (uint64_t(1) << Mask64(bit)));
}

static bool a_bt(int value, int bit) {
  return (unsigned(value) & (1u << Mask32(bit))) != 0;
}
static bool a_bt(int64_t value, int bit) {
  return (uint64_t(value) & (uint64_t(1) << Mask64(bit))) != 0;
}

AVSValue BitRotateL(AVSValue args, void*, IScriptEnvironment* ) { return (int)a_rol((unsigned int)args[0].AsInt(), args[1].AsInt()); }
AVSValue BitRotateR(AVSValue args, void*, IScriptEnvironment* ) { return (int)a_ror((unsigned int)args[0].AsInt(), args[1].AsInt()); }
AVSValue BitRotate64L(AVSValue args, void*, IScriptEnvironment*) { return (int64_t)a_rol((uint64_t)args[0].AsLong(), args[1].AsInt()); }
AVSValue BitRotate64R(AVSValue args, void*, IScriptEnvironment*) { return (int64_t)a_ror((uint64_t)args[0].AsLong(), args[1].AsInt()); }

AVSValue BitChg(AVSValue args, void*, IScriptEnvironment* ) { return a_btc(args[0].AsInt(), args[1].AsInt()); }
AVSValue BitClr(AVSValue args, void*, IScriptEnvironment* ) { return a_btr(args[0].AsInt(), args[1].AsInt()); }
AVSValue BitSet(AVSValue args, void*, IScriptEnvironment* ) { return a_bts(args[0].AsInt(), args[1].AsInt()); }
AVSValue BitTst(AVSValue args, void*, IScriptEnvironment* ) { return a_bt (args[0].AsInt(), args[1].AsInt()); }
AVSValue BitChg64(AVSValue args, void*, IScriptEnvironment*) { return a_btc(args[0].AsLong(), args[1].AsInt()); }
AVSValue BitClr64(AVSValue args, void*, IScriptEnvironment*) { return a_btr(args[0].AsLong(), args[1].AsInt()); }
AVSValue BitSet64(AVSValue args, void*, IScriptEnvironment*) { return a_bts(args[0].AsLong(), args[1].AsInt()); }
AVSValue BitTst64(AVSValue args, void*, IScriptEnvironment*) { return a_bt(args[0].AsLong(), args[1].AsInt()); }

static int numberOfSetBits(uint32_t i)
{
  i = i - ((i >> 1) & 0x55555555);
  i = (i & 0x33333333) + ((i >> 2) & 0x33333333);
  return (((i + (i >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24;
}

static int numberOfSetBits64(uint64_t i) {
  return static_cast<int>(std::bitset<64>(i).count());
}

AVSValue BitSetCount(AVSValue args, void*, IScriptEnvironment*) {
  if (args[0].IsInt())
    return numberOfSetBits(static_cast<uint32_t>(args[0].AsInt()));
  // multiple integer parameters
  int count = 0;
  for (int i = 0; i < args[0].ArraySize(); i++)
    count += numberOfSetBits(static_cast<uint32_t>(args[0][i].AsInt()));
  return count;
}

AVSValue BitSetCount64(AVSValue args, void*, IScriptEnvironment*) {
  if (args[0].IsInt())
    return numberOfSetBits64(static_cast<uint64_t>(args[0].AsLong()));
  // multiple integer parameters
  int count = 0;
  for (int i = 0; i < args[0].ArraySize(); i++)
    count += numberOfSetBits64(static_cast<uint64_t>(args[0][i].AsLong()));
  return count;
}

static const char* toUpperCase(const char* string) {
  // Make a temporary copy of the string
  char* tmp = _strdup(string);
  if (tmp == nullptr) {
    return nullptr;
  }
  // Convert the copy to uppercase
  _strupr(tmp);
  return tmp;
}
AVSValue UCase(AVSValue args, void*, IScriptEnvironment* env) { 
  const char *res = toUpperCase(args[0].AsString());
  if(res == nullptr)
    env->ThrowError("UCase: memory allocation error");
  AVSValue result = env->SaveString(res);
  free((void*)res);
  return result;
}
static const char* toLowerCase(const char* string) {
  // Make a temporary copy of the string
  char* tmp = _strdup(string);
  if (tmp == nullptr) {
    return nullptr;
  }
  // Convert the copy to lowercase
  _strlwr(tmp);
  return tmp;
}
AVSValue LCase(AVSValue args, void*, IScriptEnvironment* env) {
  const char* res = toLowerCase(args[0].AsString());
  if (res == nullptr)
    env->ThrowError("LCase: memory allocation error");
  AVSValue result = env->SaveString(res);
  free((void*)res);
  return result;
}

AVSValue StrLen(AVSValue args, void*, IScriptEnvironment* ) { 
  size_t len = strlen(args[0].AsString());
  if (len > static_cast<size_t>(std::numeric_limits<int>::max()))
    return static_cast<int64_t>(len);
  else
    return static_cast<int>(len);
}
static const char* toReversed(const char* string) {
  // Make a temporary copy of the string
  char* tmp = _strdup(string);
  if (tmp == nullptr) {
    return nullptr;
  }
  // reverse the copy
  _strrev(tmp);
  return tmp;
}

AVSValue RevStr(AVSValue args, void*, IScriptEnvironment* env) { 
  const char* res = toReversed(args[0].AsString());
  if (res == nullptr)
    env->ThrowError("RevStr: memory allocation error");
  AVSValue result = env->SaveString(res);
  free((void*)res);
  return result;
}

AVSValue LeftStr(AVSValue args, void*, IScriptEnvironment* env)
{
  const int64_t _count = args[1].AsLong();
  if (_count < 0) {
    env->ThrowError("LeftStr: Negative character count not allowed");
  }
  if (static_cast<uint64_t>(_count) > std::numeric_limits<size_t>::max() - 1) {
    env->ThrowError("LeftStr: Character count exceeds maximum allowed value");
  }
  const size_t count = static_cast<size_t>(_count);

  char* result = new(std::nothrow) char[count + 1];
  if (!result) env->ThrowError("LeftStr: malloc failure (%zu bytes)!", count + 1);
  strncpy(result, args[0].AsString(), count);
  result[count] = '\0'; // Ensure null termination
  AVSValue ret = env->SaveString(result);
  delete[] result;
  return ret;
}

AVSValue MidStr(AVSValue args, void*, IScriptEnvironment* env)
{
  const size_t maxlen = strlen(args[0].AsString());

  if (args[1].AsLong() < 1)
      env->ThrowError("MidStr: Illegal character location. Positions start with 1.");

  if (static_cast<uint64_t>(args[1].AsLong() - 1) > std::numeric_limits<size_t>::max() - 1)
    env->ThrowError("MidStr: Offset exceeds maximum allowed value");

  size_t offset = static_cast<size_t>(args[1].AsLong() - 1); // pos=1 specifies start.

  int64_t _len = args[2].AsLong(maxlen);
  if (_len < 0)
      env->ThrowError("MidStr: Character count cannot be negative");
  if (maxlen <= offset) { offset = 0; _len = 0;}

  if (static_cast<uint64_t>(_len) > std::numeric_limits<size_t>::max() - 1)
    env->ThrowError("MidStr: Character count exceeds maximum allowed value");
  size_t len = static_cast<size_t>(_len);

  if (offset + len > maxlen)
    len = maxlen - offset; // though strncpy handles premature string end

  char *result = new(std::nothrow) char[len + 1];
  if (!result) env->ThrowError("MidStr: malloc failure (%zu bytes)!", len + 1);
  strncpy(result, args[0].AsString() + offset, len);
  result[len] = '\0';

  AVSValue ret = env->SaveString(result);
  delete[] result;
  return ret;
}

AVSValue RightStr(AVSValue args, void*, IScriptEnvironment* env)
{
  const int64_t _count = args[1].AsLong();
  if (_count < 0)
    env->ThrowError("RightStr: Negative character count not allowed");

  if (static_cast<uint64_t>(_count) > std::numeric_limits<size_t>::max() - 1)
    env->ThrowError("RightStr: Character count exceeds maximum allowed value");

  size_t count = static_cast<size_t>(_count);
  const size_t len = strlen(args[0].AsString());
  if (count > len)
    count = len;
  // no error given, limit to string length
  // env->ThrowError("RightStr: Character count (%zu) exceeds string length (%zu)", count, len);

  const size_t offset = len - count;

  char* result = new(std::nothrow) char[count + 1];
  if (!result) env->ThrowError("RightStr: memory allocation failure (%zu bytes)!", count + 1);
  strncpy(result, args[0].AsString() + offset, count);
  result[count] = '\0';

  AVSValue ret = env->SaveString(result);
  delete[] result;
  return ret;
}

AVSValue ReplaceStr(AVSValue args, void*, IScriptEnvironment* env) {
  char const * const original = args[0].AsString();
  char const * const pattern = args[1].AsString();
  char const * const replacement = args[2].AsString();
  const bool case_insensitive = args[3].AsBool(false);

  const size_t replace_len = strlen(replacement);
  const size_t pattern_len = strlen(pattern);
  const size_t orig_len = strlen(original);

  size_t pattern_count = 0;
  const char * orig_ptr;
  const char * pattern_location;

  if (0 == pattern_len)
    return original;

  if (case_insensitive) {
    char *original_lower = new(std::nothrow) char[sizeof(char) * (orig_len + 1)];
    if (!original_lower) env->ThrowError("ReplaceStr: malloc failure!");
    char *pattern_lower = new(std::nothrow) char[sizeof(char) * (pattern_len + 1)];
    if (!pattern_lower) env->ThrowError("ReplaceStr: malloc failure!");

    // make them lowercase for comparison
    strcpy(original_lower, original);
    strcpy(pattern_lower, pattern);
#ifdef MSVC
    // works fine also for accented ANSI characters
    _locale_t locale = _create_locale(LC_ALL, ".ACP"); // Sets the locale to the ANSI code page obtained from the operating system.
    _strlwr_l(original_lower, locale);
    _strlwr_l(pattern_lower, locale);
    _free_locale(locale);
#else
    _strlwr(original_lower);
    _strlwr(pattern_lower);
#endif

    // find how many times the _lowercased_ pattern occurs in the _lowercased_ original string
    for (orig_ptr = original_lower; (pattern_location = strstr(orig_ptr, pattern_lower)); orig_ptr = pattern_location + pattern_len)
    {
      pattern_count++;
    }

    // allocate memory for the new string
    size_t const retlen = orig_len + pattern_count * (replace_len - pattern_len);
    char *result = new(std::nothrow) char[sizeof(char) * (retlen + 1)];
    if (!result) env->ThrowError("ReplaceStr: malloc failure!");
    *result = 0;

    // copy the original string,
    // replacing all the instances of the pattern
    const char * orig_upper_ptr;
    char * result_ptr = result;
    // handling dual pointer set: orig, uppercase
    for (orig_ptr = original, orig_upper_ptr = original_lower;
      (pattern_location = strstr(orig_upper_ptr, pattern_lower));
      orig_upper_ptr = pattern_location + pattern_len, orig_ptr = original + (orig_upper_ptr - original_lower))
    {
      const size_t skiplen = pattern_location - orig_upper_ptr;
      // copy the section until the occurence of the pattern
      strncpy(result_ptr, orig_ptr, skiplen);
      result_ptr += skiplen;
      // copy the replacement
      strncpy(result_ptr, replacement, replace_len);
      result_ptr += replace_len;
    }
    // copy rest
    strcpy(result_ptr, orig_ptr);
    AVSValue ret = env->SaveString(result);
    delete[] result;
    delete[] original_lower;
    delete[] pattern_lower;
    return ret;
  }

  // old case sensitive version

    // find how many times the pattern occurs in the original string
  for (orig_ptr = original; (pattern_location = strstr(orig_ptr, pattern)); orig_ptr = pattern_location + pattern_len)
  {
    pattern_count++;
  }

  // allocate memory for the new string
  size_t const retlen = orig_len + pattern_count * (replace_len - pattern_len);
  char *result = new(std::nothrow) char[sizeof(char) * (retlen + 1)];
  if (!result) env->ThrowError("ReplaceStr: malloc failure!");
  *result = 0;

  // copy the original string,
  // replacing all the instances of the pattern
  char * result_ptr = result;
  for (orig_ptr = original; (pattern_location = strstr(orig_ptr, pattern)); orig_ptr = pattern_location + pattern_len)
  {
    const size_t skiplen = pattern_location - orig_ptr;
    // copy the section until the occurence of the pattern
    strncpy(result_ptr, orig_ptr, skiplen);
    result_ptr += skiplen;
    // copy the replacement
    strncpy(result_ptr, replacement, replace_len);
    result_ptr += replace_len;
  }
  // copy rest
  strcpy(result_ptr, orig_ptr);
  AVSValue ret = env->SaveString(result);
  delete[] result;
  return ret;
}

AVSValue TrimLeft(AVSValue args, void*, IScriptEnvironment* env)
{
  char const *original = args[0].AsString();
  char const *s = original;
  char ch;
  // space, npsp, tab
  while ((ch = *s) == (char)32 || ch == (char)160 || ch == (char)9)
    s++;

  if (original == s)
    return args[0]; // avoid SaveString if no change

  return env->SaveString(s);
}

AVSValue TrimRight(AVSValue args, void*, IScriptEnvironment* env)
{
  char const *original = args[0].AsString();
  size_t len = strlen(original);
  if (len == 0)
    return args[0]; // avoid SaveString if no change

  size_t orig_len = len;
  char const *s = original + len;

  char ch;
  // space, npsp, tab
  while ((len > 0) && ((ch = *--s) == (char)32 || ch == (char)160 || ch == (char)9)) {
    len--;
  }

  if(orig_len == len)
    return args[0]; // avoid SaveString if no change

  if (len == 0)
    return env->SaveString("");

  size_t retlen = s - original + 1;

  char *result = new(std::nothrow) char[sizeof(char) * (retlen + 1)];
  if (!result) env->ThrowError("TrimRight: malloc failure!");
  strncpy(result, original, retlen);
  result[retlen] = 0;

  AVSValue ret = env->SaveString(result);
  delete[] result;
  return ret;
}

AVSValue TrimAll(AVSValue args, void*, IScriptEnvironment* env)
{
  // not simplify with calling Left/Right, avoid double SaveStrings

  // like TrimLeft
  char const *original = args[0].AsString();
  if (!*original)
    return args[0]; // avoid SaveString if no change

  char ch;
  // space, npsp, tab
  while ((ch = *original) == (char)32 || ch == (char)160 || ch == (char)9)
    original++;

  // almost like TrimRight
  size_t len = strlen(original);
  if (len == 0)
    return env->SaveString("");

  size_t orig_len = len;
  char const *s = original + len;

  // space, npsp, tab
  while ((len > 0) && ((ch = *--s) == (char)32 || ch == (char)160 || ch == (char)9))
    len--;

  if (orig_len == len)
    return env->SaveString(original); // nothing to cut from right

  if (len == 0)
    return env->SaveString(""); // full cut

  size_t retlen = s - original + 1;

  char *result = new(std::nothrow) char[sizeof(char) * (retlen + 1)];
  if (!result) env->ThrowError("TrimAll: malloc failure!");
  strncpy(result, original, retlen);
  result[retlen] = 0;

  AVSValue ret = env->SaveString(result);
  delete[] result;
  return ret;
}


AVSValue StrCmp(AVSValue args, void*, IScriptEnvironment*)
{
  return lstrcmp( args[0].AsString(), args[1].AsString() );
}

AVSValue StrCmpi(AVSValue args, void*, IScriptEnvironment*)
{
  return lstrcmpi( args[0].AsString(), args[1].AsString() );
}

AVSValue FindStr(AVSValue args, void*, IScriptEnvironment*)
{
  const char *pdest = strstr( args[0].AsString(),args[1].AsString() );
  int result = (int)(pdest - args[0].AsString() + 1);
  if (pdest == NULL) result = 0;
  return result;
}

// FIXME: to v11 64 bit support
AVSValue Rand(AVSValue args, void*, IScriptEnvironment*)
 { int limit = args[0].AsInt(RAND_MAX);
   bool scale_mode = args[1].AsBool((abs(limit) > RAND_MAX));

   if (args[2].AsBool(false)) srand( (unsigned) time(NULL) ); //seed

   if (scale_mode) {
      double f = 1.0 / (RAND_MAX + 1.0);
      return int(f * rand() * limit);
   }
   else { //modulus mode
      int s = (limit < 0 ? -1 : 1);
      if (limit==0) return 0;
       else return s * rand() % limit;
   }
 }

AVSValue Select(AVSValue args, void*, IScriptEnvironment* env)
{
  // arraysize is still int
  int64_t i = args[0].AsLong();
  if ((args[1].ArraySize() <= i) || (i < 0) || (i > INT_MAX))
    env->ThrowError("Select: Index value out of range");
  return args[1][static_cast<int>(i)];
}

AVSValue NOP(AVSValue args, void*, IScriptEnvironment*) { return 0;}

AVSValue Undefined(AVSValue args, void*, IScriptEnvironment*) { return AVSValue();}

AVSValue Exist(AVSValue args, void*, IScriptEnvironment*nv) {
  const char *filename = args[0].AsString();
#ifdef AVS_POSIX
  constexpr bool utf8default = true;
#else
  constexpr bool utf8default = false;
#endif
  const bool utf8 = args[1].AsBool(utf8default);

  if (strchr(filename, '*') || strchr(filename, '?')) // wildcard
    return false;

#ifdef AVS_WINDOWS
  if (utf8) {
    // fixme/enhance me: check win codepage 65001 UTF8 and do like posix native utf8
    // (remark applies to all utf8 in avs+)
    auto wsource = Utf8ToWideChar(filename);
    std::wstring filename_w = wsource.get();
    return fs::exists(filename_w);
  }
#endif
  return fs::exists(filename);
}


//WE ->

// Spline functions to generate and evaluate a natural bicubic spline
void spline(double x[], double y[], int n, double y2[])
{
  int i, k;
  double p, qn, sig, un, * u;

  u = new double[n];

  y2[1] = u[1] = 0.0;

  for (i = 2; i <= n - 1; i++) {
    sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1]);
    p = sig * y2[i - 1] + 2.0;
    y2[i] = (sig - 1.0) / p;
    u[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]);
    u[i] = (6.0 * u[i] / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p;
  }
  qn = un = 0.0;
  y2[n] = (un - qn * u[n - 1]) / (qn * y2[n - 1] + 1.0);
  for (k = n - 1; k >= 1; k--) {
    y2[k] = y2[k] * y2[k + 1] + u[k];
  }

  delete[] u;
}

int splint(double xa[], double ya[], double y2a[], int n, double x, double& y, bool cubic)
{
  int klo, khi, k;
  double h, b, a;

  klo = 1;
  khi = n;
  while (khi - klo > 1) {
    k = (khi + klo) >> 1;
    if (xa[k] > x) khi = k;
    else klo = k;
  }
  h = xa[khi] - xa[klo];
  if (h == 0.0) {
    y = 0.0;
    return -1;	// all x's have to be different
  }
  a = (xa[khi] - x) / h;
  b = (x - xa[klo]) / h;

  if (cubic) {
    y = a * ya[klo] + b * ya[khi] + ((a * a * a - a) * y2a[klo] + (b * b * b - b) * y2a[khi]) * (h * h) / 6.0;
  }
  else {
    y = a * ya[klo] + b * ya[khi];
  }
  return 0;
}

// the script functions
AVSValue AVSChr(AVSValue args, void*, IScriptEnvironment* env)
{
  char s[2];

  s[0] = (char)(args[0].AsInt());
  s[1] = 0;
  return env->SaveString(s);
}

AVSValue AVSOrd(AVSValue args, void*, IScriptEnvironment*)
{
    return (int)args[0].AsString()[0] & 0xFF;
}

AVSValue FillStr(AVSValue args, void*, IScriptEnvironment* env )
{
    const int64_t _count = args[0].AsLong();
    if (_count <= 0)
      env->ThrowError("FillStr: Repeat count must be greater than zero!");

    const char *str = args[1].AsString(" ");
    const size_t len_to_repeat = strlen(str);
    if (len_to_repeat == 0)
      return str;

    constexpr size_t max_size_t = std::numeric_limits<size_t>::max();
    size_t max_repeats = (max_size_t - 1) / len_to_repeat;

    size_t count = static_cast<size_t>(_count);
    if (count > max_repeats)
      env->ThrowError("FillStr: too many repeats, resulting string exceeds the maximum allowed length!");

    const size_t total = count * len_to_repeat;

    char *buff = new(std::nothrow) char[total+1];
    if (!buff)
      env->ThrowError("FillStr: memory allocation failure (%zu bytes)!", total + 1);

    if (len_to_repeat == 1)
      std::fill_n(buff, total, str[0]);
    else {
      for (size_t i = 0; i < count; i++)
        memcpy(buff + i * len_to_repeat, str, len_to_repeat);
    }
    buff[total] = '\0';

    AVSValue ret = env->SaveString(buff);
    delete[] buff;
    return ret;
}

AVSValue AVSTime(AVSValue args, void*, IScriptEnvironment* env)
{
  time_t lt_t;
  struct tm* lt;
  time(&lt_t);
  lt = localtime(&lt_t);
  char s[1024];
  strftime(s, 1024, args[0].AsString(""), lt);
  s[1023] = 0;
  return env->SaveString(s);
}

// v11: 64 bit double precision
AVSValue Spline(AVSValue args, void*, IScriptEnvironment* env)
{
  int n;
  double x, y;
  int i;
  bool cubic;

  AVSValue coordinates;

  x = args[0].AsFloat(0);
  coordinates = args[1];
  cubic = args[2].AsBool(true);

  n = coordinates.ArraySize();

  if (n < 4 || n & 1) env->ThrowError("To few arguments for Spline");

  n = n / 2;

  const size_t work_array_stride = static_cast<size_t>(n) + 1;
  std::vector<double> buf(work_array_stride * 3);
  double* xa = buf.data();
  double* ya = xa + work_array_stride;
  double* y2a = ya + work_array_stride;

  for (i = 1; i <= n; i++) {
    xa[i] = coordinates[(i - 1) * 2 + 0].AsFloat(0);
    ya[i] = coordinates[(i - 1) * 2 + 1].AsFloat(0);
  }

  for (i = 1; i < n; i++) {
    if (xa[i] >= xa[i + 1]) env->ThrowError("Spline: all x values have to be different and in ascending order!");
  }

  spline(xa, ya, n, y2a);
  splint(xa, ya, y2a, n, x, y, cubic);

  return y;
}

// WE <-

static inline const VideoInfo& VI(const AVSValue& arg) { return arg.AsClip()->GetVideoInfo(); }

static const std::map<int, std::string> pixel_format_table =
{ // names for lookup by pixel_type or name
  {VideoInfo::CS_BGR24, "RGB24"},
  {VideoInfo::CS_BGR32, "RGB32"},
  {VideoInfo::CS_YUY2 , "YUY2"},
  {VideoInfo::CS_YV24 , "YV24"},
  {VideoInfo::CS_YV16 , "YV16"},
  {VideoInfo::CS_YV12 , "YV12"},
  {VideoInfo::CS_I420 , "YV12"},
  {VideoInfo::CS_YUV9 , "YUV9"},
  {VideoInfo::CS_YV411, "YV411"},
  {VideoInfo::CS_Y8   , "Y8"},

  {VideoInfo::CS_YUV420P10, "YUV420P10"},
  {VideoInfo::CS_YUV422P10, "YUV422P10"},
  {VideoInfo::CS_YUV444P10, "YUV444P10"},
  {VideoInfo::CS_Y10      , "Y10"},
  {VideoInfo::CS_YUV420P12, "YUV420P12"},
  {VideoInfo::CS_YUV422P12, "YUV422P12"},
  {VideoInfo::CS_YUV444P12, "YUV444P12"},
  {VideoInfo::CS_Y12      , "Y12"},
  {VideoInfo::CS_YUV420P14, "YUV420P14"},
  {VideoInfo::CS_YUV422P14, "YUV422P14"},
  {VideoInfo::CS_YUV444P14, "YUV444P14"},
  {VideoInfo::CS_Y14      , "Y14"},
  {VideoInfo::CS_YUV420P16, "YUV420P16"},
  {VideoInfo::CS_YUV422P16, "YUV422P16"},
  {VideoInfo::CS_YUV444P16, "YUV444P16"},
  {VideoInfo::CS_Y16      , "Y16"},
  {VideoInfo::CS_YUV420PS , "YUV420PS"},
  {VideoInfo::CS_YUV422PS , "YUV422PS"},
  {VideoInfo::CS_YUV444PS , "YUV444PS"},
  {VideoInfo::CS_Y32      , "Y32"},
  {VideoInfo::CS_YS       , "YS"},

  {VideoInfo::CS_BGR48    , "RGB48"},
  {VideoInfo::CS_BGR64    , "RGB64"},

  {VideoInfo::CS_RGBP     , "RGBP"},
  {VideoInfo::CS_RGBP10   , "RGBP10"},
  {VideoInfo::CS_RGBP12   , "RGBP12"},
  {VideoInfo::CS_RGBP14   , "RGBP14"},
  {VideoInfo::CS_RGBP16   , "RGBP16"},
  {VideoInfo::CS_RGBPS    , "RGBPS"},

  {VideoInfo::CS_YUVA420, "YUVA420"},
  {VideoInfo::CS_YUVA422, "YUVA422"},
  {VideoInfo::CS_YUVA444, "YUVA444"},
  {VideoInfo::CS_YUVA420P10, "YUVA420P10"},
  {VideoInfo::CS_YUVA422P10, "YUVA422P10"},
  {VideoInfo::CS_YUVA444P10, "YUVA444P10"},
  {VideoInfo::CS_YUVA420P12, "YUVA420P12"},
  {VideoInfo::CS_YUVA422P12, "YUVA422P12"},
  {VideoInfo::CS_YUVA444P12, "YUVA444P12"},
  {VideoInfo::CS_YUVA420P14, "YUVA420P14"},
  {VideoInfo::CS_YUVA422P14, "YUVA422P14"},
  {VideoInfo::CS_YUVA444P14, "YUVA444P14"},
  {VideoInfo::CS_YUVA420P16, "YUVA420P16"},
  {VideoInfo::CS_YUVA422P16, "YUVA422P16"},
  {VideoInfo::CS_YUVA444P16, "YUVA444P16"},
  {VideoInfo::CS_YUVA420PS , "YUVA420PS"},
  {VideoInfo::CS_YUVA422PS , "YUVA422PS"},
  {VideoInfo::CS_YUVA444PS , "YUVA444PS"},

  {VideoInfo::CS_RGBAP     , "RGBAP"},
  {VideoInfo::CS_RGBAP10   , "RGBAP10"},
  {VideoInfo::CS_RGBAP12   , "RGBAP12"},
  {VideoInfo::CS_RGBAP14   , "RGBAP14"},
  {VideoInfo::CS_RGBAP16   , "RGBAP16"},
  {VideoInfo::CS_RGBAPS    , "RGBAPS"},

  {VideoInfo::CS_YUV440    , "YUV440"},
  {VideoInfo::CS_YUV440P10 , "YUV440P10"},
  {VideoInfo::CS_YUV440P12 , "YUV440P12"},
  {VideoInfo::CS_YUV440P14 , "YUV440P14"},
  {VideoInfo::CS_YUV440P16 , "YUV440P16"},
  {VideoInfo::CS_YUV440PS  , "YUV440PS"},

  {VideoInfo::CS_YUVA440    , "YUVA440"},
  {VideoInfo::CS_YUVA440P10 , "YUVA440P10"},
  {VideoInfo::CS_YUVA440P12 , "YUVA440P12"},
  {VideoInfo::CS_YUVA440P14 , "YUVA440P14"},
  {VideoInfo::CS_YUVA440P16 , "YUVA440P16"},
  {VideoInfo::CS_YUVA440PS  , "YUVA440PS"},

  {VideoInfo::CS_YUV411P10 , "YUV411P10"},
  {VideoInfo::CS_YUV411P12 , "YUV411P12"},
  {VideoInfo::CS_YUV411P14 , "YUV411P14"},
  {VideoInfo::CS_YUV411P16 , "YUV411P16"},
  {VideoInfo::CS_YUV411PS  , "YUV411PS"},

  {VideoInfo::CS_YUVA411    , "YUVA411"},
  {VideoInfo::CS_YUVA411P10 , "YUVA411P10"},
  {VideoInfo::CS_YUVA411P12 , "YUVA411P12"},
  {VideoInfo::CS_YUVA411P14 , "YUVA411P14"},
  {VideoInfo::CS_YUVA411P16 , "YUVA411P16"},
  {VideoInfo::CS_YUVA411PS  , "YUVA411PS"},

  {VideoInfo::CS_YUV410    , "YUV9"},
  {VideoInfo::CS_YUV410P10 , "YUV410P10"},
  {VideoInfo::CS_YUV410P12 , "YUV410P12"},
  {VideoInfo::CS_YUV410P14 , "YUV410P14"},
  {VideoInfo::CS_YUV410P16 , "YUV410P16"},
  {VideoInfo::CS_YUV410PS  , "YUV410PS"},

  {VideoInfo::CS_YUVA410    , "YUVA410"},
  {VideoInfo::CS_YUVA410P10 , "YUVA410P10"},
  {VideoInfo::CS_YUVA410P12 , "YUVA410P12"},
  {VideoInfo::CS_YUVA410P14 , "YUVA410P14"},
  {VideoInfo::CS_YUVA410P16 , "YUVA410P16"},
  {VideoInfo::CS_YUVA410PS  , "YUVA410PS"},

  {VideoInfo::CS_YA8,  "YA8"},
  {VideoInfo::CS_YA10, "YA10"},
  {VideoInfo::CS_YA12, "YA12"},
  {VideoInfo::CS_YA14, "YA14"},
  {VideoInfo::CS_YA16, "YA16"},
  {VideoInfo::CS_YAS,  "YAS"},

  // 16 bit float (half) samples, V15
  {VideoInfo::CS_YUV420PH  , "YUV420PH"},
  {VideoInfo::CS_YUV422PH  , "YUV422PH"},
  {VideoInfo::CS_YUV444PH  , "YUV444PH"},
  {VideoInfo::CS_YUV440PH  , "YUV440PH"},
  {VideoInfo::CS_YUV411PH  , "YUV411PH"},
  {VideoInfo::CS_YUV410PH  , "YUV410PH"},
  {VideoInfo::CS_YH        , "YH"},
  {VideoInfo::CS_RGBPH     , "RGBPH"},
  {VideoInfo::CS_RGBAPH    , "RGBAPH"},
  {VideoInfo::CS_YUVA420PH , "YUVA420PH"},
  {VideoInfo::CS_YUVA422PH , "YUVA422PH"},
  {VideoInfo::CS_YUVA444PH , "YUVA444PH"},
  {VideoInfo::CS_YUVA440PH , "YUVA440PH"},
  {VideoInfo::CS_YUVA411PH , "YUVA411PH"},
  {VideoInfo::CS_YUVA410PH , "YUVA410PH"},
  {VideoInfo::CS_YAH       , "YAH"}
};

static const std::multimap<int, std::string> pixel_format_table_ex =
{ // alternative names for lookup by name (multimap!)
  {VideoInfo::CS_YV24 , "YUV444"},
  {VideoInfo::CS_YV16 , "YUV422"},
  {VideoInfo::CS_YV12 , "YUV420"},
  {VideoInfo::CS_YV411, "YUV411"},
  {VideoInfo::CS_YUV410, "YUV410"},
  {VideoInfo::CS_RGBP , "RGBP8"},
  {VideoInfo::CS_RGBAP, "RGBAP8"},
  {VideoInfo::CS_YV24 , "YUV444P8"},
  {VideoInfo::CS_YV16 , "YUV422P8"},
  {VideoInfo::CS_YV12 , "YUV420P8"},
  {VideoInfo::CS_YV411, "YUV411P8"},
  {VideoInfo::CS_YUVA420, "YUVA420P8"},
  {VideoInfo::CS_YUVA422, "YUVA422P8"},
  {VideoInfo::CS_YUVA444, "YUVA444P8"},
  {VideoInfo::CS_YUV440 , "YUV440P8"},
  {VideoInfo::CS_YUVA440, "YUVA440P8"},
  {VideoInfo::CS_YUVA411, "YUVA411P8"},
  {VideoInfo::CS_YUV410,  "YUV410P8"},
  {VideoInfo::CS_YUVA410, "YUVA410P8"},
  {VideoInfo::CS_Y32,  "YS"},
  {VideoInfo::CS_YS,   "YF32"},
  {VideoInfo::CS_YAS,  "YAF32"},
  {VideoInfo::CS_YUV420PS,  "YUV420PF32"},
  {VideoInfo::CS_YUV422PS,  "YUV422PF32"},
  {VideoInfo::CS_YUV444PS,  "YUV444PF32"},
  {VideoInfo::CS_RGBPS   ,  "RGBPF32"},
  {VideoInfo::CS_YUVA420PS, "YUVA420PF32"},
  {VideoInfo::CS_YUVA422PS, "YUVA422PF32"},
  {VideoInfo::CS_YUVA444PS, "YUVA444PF32"},
  {VideoInfo::CS_RGBAPS   , "RGBAPF32"},
  {VideoInfo::CS_YUV440PS , "YUV440PF32"},
  {VideoInfo::CS_YUVA440PS, "YUVA440PF32"},
  {VideoInfo::CS_YUV411PS , "YUV411PF32"},
  {VideoInfo::CS_YUVA411PS, "YUVA411PF32"},
  {VideoInfo::CS_YUV410PS , "YUV410PF32"},
  {VideoInfo::CS_YUVA410PS, "YUVA410PF32"},
  // 16 bit float (half), like the F32 names above (FFmpeg style: GRAYF16, YAF16, GBRPF16)
  {VideoInfo::CS_YUV420PH  , "YUV420PF16"},
  {VideoInfo::CS_YUV422PH  , "YUV422PF16"},
  {VideoInfo::CS_YUV444PH  , "YUV444PF16"},
  {VideoInfo::CS_YUV440PH  , "YUV440PF16"},
  {VideoInfo::CS_YUV411PH  , "YUV411PF16"},
  {VideoInfo::CS_YUV410PH  , "YUV410PF16"},
  {VideoInfo::CS_YH        , "YF16"},
  {VideoInfo::CS_RGBPH     , "RGBPF16"},
  {VideoInfo::CS_RGBAPH    , "RGBAPF16"},
  {VideoInfo::CS_YUVA420PH , "YUVA420PF16"},
  {VideoInfo::CS_YUVA422PH , "YUVA422PF16"},
  {VideoInfo::CS_YUVA444PH , "YUVA444PF16"},
  {VideoInfo::CS_YUVA440PH , "YUVA440PF16"},
  {VideoInfo::CS_YUVA411PH , "YUVA411PF16"},
  {VideoInfo::CS_YUVA410PH , "YUVA410PF16"},
  {VideoInfo::CS_YAH       , "YAF16"}
};

const char *GetPixelTypeName(const int pixel_type)
{
  auto it = pixel_format_table.find(pixel_type);
  if (it == pixel_format_table.end())
    return "";
  return (it->second).c_str();
}

int GetPixelTypeFromName(const char *pixeltypename)
{
  std::string name_to_find = pixeltypename;
  for (auto & c: name_to_find) c = asciiToUpper(c); // uppercase input string
  for (auto it = pixel_format_table.begin(); it != pixel_format_table.end(); it++)
  {
    if ((it->second).compare(name_to_find) == 0)
      return it->first;
  }
  // find by alternative names e.g. YUV420 or YUV420P8 instead of YV12
  for (auto it = pixel_format_table_ex.begin(); it != pixel_format_table_ex.end(); it++)
  {
    if ((it->second).compare(name_to_find) == 0)
      return it->first;
  }
  return VideoInfo::CS_UNKNOWN;
}


int GetBitsArg(const AVSValue& bits, const char* filter_name, bool* is_float16, IScriptEnvironment* env)
{
  *is_float16 = false;
  if (bits.IsInt()) // 'i' or 'l'; 32 is 32 bit float, as always
    return (int)bits.AsLong();
  if (!bits.IsFloat())
    env->ThrowError("%s: 'bits' must be a number", filter_name);
  // a float value means a float format: 16.0 (16 bit float) or 32.0 (32 bit float)
  const double b = bits.AsFloat();
  if (b == 16.0) {
    *is_float16 = true;
    return 16;
  }
  if (b == 32.0)
    return 32;
  env->ThrowError("%s: a float 'bits' value means a float format, 16.0 (16 bit float) or 32.0 (32 bit float), not %g",
    filter_name, b);
  return 0;
}

AVSValue PixelType (AVSValue args, void*, IScriptEnvironment*) {
  return GetPixelTypeName(VI(args[0]).pixel_type);
}

// AVS+
AVSValue ColorSpaceNameToPixelType (AVSValue args, void*, IScriptEnvironment*) {
  return GetPixelTypeFromName(args[0].AsString());
}

AVSValue Width(AVSValue args, void*, IScriptEnvironment*) { return VI(args[0]).width; }
AVSValue Height(AVSValue args, void*, IScriptEnvironment*) { return VI(args[0]).height; }
AVSValue FrameCount(AVSValue args, void*, IScriptEnvironment*) { return VI(args[0]).num_frames; }
AVSValue FrameRate(AVSValue args, void*, IScriptEnvironment*) { const VideoInfo& vi = VI(args[0]); return (double)vi.fps_numerator / vi.fps_denominator; } // maximise available precision
AVSValue FrameRateNumerator(AVSValue args, void*, IScriptEnvironment*) { return (int)VI(args[0]).fps_numerator; } // unsigned int truncated to int
AVSValue FrameRateDenominator(AVSValue args, void*, IScriptEnvironment*) { return (int)VI(args[0]).fps_denominator; } // unsigned int truncated to int
AVSValue AudioRate(AVSValue args, void*, IScriptEnvironment*) { return VI(args[0]).audio_samples_per_second; }
AVSValue AudioLength(AVSValue args, void*, IScriptEnvironment*) { return VI(args[0]).num_audio_samples; }  // since v11 not truncated to int
AVSValue AudioLengthLo(AVSValue args, void*, IScriptEnvironment*) { return (int)(VI(args[0]).num_audio_samples % (unsigned)args[1].AsInt(1000000000)); }
AVSValue AudioLengthHi(AVSValue args, void*, IScriptEnvironment*) { return (int)(VI(args[0]).num_audio_samples / (unsigned)args[1].AsInt(1000000000)); }
AVSValue AudioLengthS(AVSValue args, void*, IScriptEnvironment* env) {
    char s[32];
#ifdef AVS_WINDOWS
    return env->SaveString(_i64toa(VI(args[0]).num_audio_samples, s, 10));
#else
    sprintf(s, "%" PRId64, VI(args[0]).num_audio_samples);
    return env->SaveString(s);
#endif
}
AVSValue AudioLengthF(AVSValue args, void*, IScriptEnvironment*) { return static_cast<double>(VI(args[0]).num_audio_samples); } // at least this will give an order of the size. 
// Since v11 it has of little use: AudioLength now can return int64, 
// anyway, cast to double instead of float

AVSValue AudioDuration(AVSValue args, void*, IScriptEnvironment*) {
  const VideoInfo& vi = VI(args[0]);
  return (double)vi.num_audio_samples / vi.audio_samples_per_second;
}

AVSValue AudioChannels(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).HasAudio() ? VI(args[0]).nchannels : 0; }
AVSValue AudioBits(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).BytesPerChannelSample()*8; }
AVSValue IsAudioFloat(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsSampleType(SAMPLE_FLOAT); }
AVSValue IsAudioInt(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsSampleType(SAMPLE_INT8 | SAMPLE_INT16 | SAMPLE_INT24 | SAMPLE_INT32 ); }
AVSValue IsChannelMaskKnown(AVSValue args, void*, IScriptEnvironment*) { return VI(args[0]).IsChannelMaskKnown(); }
AVSValue GetChannelMask(AVSValue args, void*, IScriptEnvironment*) { return (int)VI(args[0]).GetChannelMask(); }

AVSValue IsRGB(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsRGB(); }
AVSValue IsRGB24(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsRGB24(); }
AVSValue IsRGB32(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsRGB32(); }
AVSValue IsYUV(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsYUV(); }
AVSValue IsYUY2(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsYUY2(); }
AVSValue IsY8(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsY8(); }
AVSValue IsYV12(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsYV12(); }
AVSValue IsYV16(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsYV16(); }
AVSValue IsYV24(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsYV24(); }
AVSValue IsYV411(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsYV411(); }
AVSValue IsPlanar(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsPlanar(); }
AVSValue IsInterleaved(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsColorSpace(VideoInfo::CS_INTERLEAVED); }
AVSValue IsFieldBased(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsFieldBased(); }
AVSValue IsFrameBased(AVSValue args, void*, IScriptEnvironment*) {  return !VI(args[0]).IsFieldBased(); }
AVSValue GetParity(AVSValue args, void*, IScriptEnvironment*) {  return args[0].AsClip()->GetParity(args[1].AsInt(0)); }

AVSValue HasVideo(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).HasVideo(); }
AVSValue HasAudio(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).HasAudio(); }

// printf-like formatting of a single number, for String(x, format) and Format's {x:spec}.
// The argument type passed to printf must follow the conversion letter, not the value type:
// the documented use is an integer value with a float format, e.g. String(frame, "%05.0f").
// Exactly one conversion is allowed. The user's C type size prefix (h, l, ll, L, I64...) is dropped,
// the value's own type decides: int32 or int64 (PRId64 prefix inserted), floating point as double.
// v must be a number (IsFloat). Returns a string saved by env.
static const char* FormatNumber(const AVSValue& v, const char* fmt, bool require_conversion, const char* fname, IScriptEnvironment* env)
{
  std::string newfmt;
  char conversion = 0;
  size_t conversion_pos = 0; // where the conversion letter goes in newfmt
  for (const char* p = fmt; *p; ) {
    if (*p != '%') { newfmt += *p++; continue; }
    if (p[1] == '%') { newfmt += "%%"; p += 2; continue; }
    if (conversion)
      env->ThrowError("%s: only one conversion is allowed in the format string \"%s\"", fname, fmt);
    newfmt += *p++; // '%'
    while (*p && strchr("-+ #0", *p)) newfmt += *p++; // flags
    while (isAsciiDigit(*p)) newfmt += *p++; // width
    if (*p == '.') {
      newfmt += *p++;
      while (isAsciiDigit(*p)) newfmt += *p++; // precision
    }
    while (*p && strchr("hlLqjztIw", *p)) { // C type size prefix: dropped
      if (*p == 'I' && ((p[1] == '6' && p[2] == '4') || (p[1] == '3' && p[2] == '2')))
        p += 2;
      p++;
    }
    if (!*p || !strchr("diuoxXfFeEgGaA", *p))
      env->ThrowError("%s: invalid format string \"%s\", a single numeric conversion is allowed: "
        "%%[flags][width][.precision] and one of d i u o x X f F e E g G a A", fname, fmt);
    conversion = *p++;
    conversion_pos = newfmt.size();
    newfmt += conversion;
  }

  if (!conversion) {
    if (require_conversion)
      env->ThrowError("%s: no numeric conversion in the format \"%s\"", fname, fmt);
    return env->Sprintf(newfmt.c_str()); // text only, "%%" -> "%"
  }

  if (strchr("fFeEgGaA", conversion)) {
    // a 32 bit float is passed with its exact value (promoted to double anyway)
    const double d = v.IsFloatfStrict() ? (double)v.AsFloatf() : v.AsFloat();
    return env->Sprintf(newfmt.c_str(), d);
  }

  // integer conversion; a floating point value is truncated like Int()
  const bool is_integer = v.IsInt() || v.IsLongStrict();
  const int64_t i = is_integer ? v.AsLong() : DoubleToInt64(std::trunc(v.AsFloat()), fname, env);
  if (v.IsLongStrict() || i < INT_MIN || i > INT_MAX) {
    // 64 bit: insert the length modifier of PRId64 ("ll" or "I64", compiler dependent)
    newfmt.insert(conversion_pos, std::string(PRId64, sizeof(PRId64) - 2));
    return env->Sprintf(newfmt.c_str(), i);
  }
  return env->Sprintf(newfmt.c_str(), (int)i); // e.g. String(-1, "%x") = "ffffffff", like Hex
}

AVSValue String(AVSValue args, void*, IScriptEnvironment* env)
{
  if (args[0].IsString()) return args[0];
  if (args[0].IsBool()) return (args[0].AsBool() ? "true" : "false");
  if (args[0].IsFunction()) return args[0].AsFunction()->ToString(env);
  if (args[1].Defined()) {
    if (!args[0].IsFloat()) // IsFloat: any integer or floating point
      return "";
    return FormatNumber(args[0], args[1].AsString(), false, "String", env);
  }
  else {
    // standard behaviour
    if (args[0].IsLongStrict()) {
      char s[21];
      sprintf(s, "%" PRId64, args[0].AsLong());
      return env->SaveString(s);
    }
    if (args[0].IsInt()) {
      char s[12]; // with sign: worst case 11
      sprintf(s, "%d", args[0].AsInt());
      return env->SaveString(s);
    }
    if (args[0].IsFloat()) { // for double as well.
      // "%lf" prints all integer digits: up to 309 for DBL_MAX, plus sign, '.', 6 decimals and '\0'
      // '.' decimal point regardless of the process locale
      return env->SaveString(sprintf_c("%lf", args[0].AsFloat()).c_str());
    }
  }
  return "";
}

AVSValue Hex(AVSValue args, void*, IScriptEnvironment* env)
{
  int n = args[0].AsInt();
  int wid = args[1].AsInt(0); // 0..8 is the minimum width of the returned string
  wid = (wid<0) ? 0 : (wid > 8) ? 8 : wid;
  char buf[8 + 1];
  sprintf_s(buf, "%0*X", wid, n); // uppercase, unlike <=r2580
  return env->SaveString(buf);
}

// 64 bit pair of Hex, like HexValue64 for HexValue: Hex(-1) = "FFFFFFFF", Hex64(-1) = "FFFFFFFFFFFFFFFF"
AVSValue Hex64(AVSValue args, void*, IScriptEnvironment* env)
{
  const int64_t n = args[0].AsLong();
  int wid = args[1].AsInt(0); // 0..16 is the minimum width of the returned string
  wid = (wid < 0) ? 0 : (wid > 16) ? 16 : wid;
  char buf[16 + 1];
  snprintf(buf, sizeof(buf), "%0*" PRIX64, wid, (uint64_t)n);
  return env->SaveString(buf);
}

static std::string AVSValue_to_string(AVSValue v, IScriptEnvironment* env) {
  if (v.IsString()) return v.AsString();
  if (v.IsBool()) return v.AsBool() ? "true" : "false";
  if (v.IsFunction()) return v.AsFunction()->ToString(env);
  if (v.IsInt()) return std::to_string(v.AsLong()); // AsLong handles both 32 and 64-bit int
  if (v.IsFloatfStrict()) return float_to_string(v.AsFloatf()); // 32 bit float: its own shortest digits
  if (v.IsFloat()) return double_to_string(v.AsFloat());
  return "";
}


// Formatting function with parameter list with ordered, indexed or named replacements
AVSValue FormatString(AVSValue args, void*, IScriptEnvironment* env)
{
  // Format("{} {}!", "Hello", "world")
  // max_pixel_value = 255
  // Format("max pixel value = {max_pixel_value}!")
  // Format("Pi={1} x={0} y={0}!", 12, Pi())
  // Format("{:.2f} {w:05d}", Pi(), ["w", 12]) // since 3.7.6: optional printf-like spec after ':'
  std::string format = args[0].AsString();
  int numargs = args[1].ArraySize();

  // value to text, with the optional spec: numbers only, "%" prefix optional ("{x:.3f}", "{x:%.3f}")
  auto value_to_text = [env](const AVSValue& v, const std::string& spec) -> std::string {
    if (spec.empty())
      return AVSValue_to_string(v, env); // simple, type dependent formatting
    if (!v.IsFloat()) // any integer or floating point
      env->ThrowError("Format: format specification \"%s\" is allowed only for numbers", spec.c_str());
    const std::string fmt = spec[0] == '%' ? spec : "%" + spec;
    // exactly one conversion, no text around it: one '%', ends with the conversion letter
    if (fmt.find('%', 1) != std::string::npos || !strchr("diuoxXfFeEgGaA", fmt.back()))
      env->ThrowError("Format: invalid format specification \"%s\", it must be a single numeric conversion: "
        "[%%][flags][width][.precision] and one of d i u o x X f F e E g G a A", spec.c_str());
    return FormatNumber(v, fmt.c_str(), true /* require_conversion */, "Format" /* who gives the error*/, env);
  };

  // (name), value pairs, name can be empty
  std::vector<std::pair<std::string, AVSValue>> sv;
  for (int i = 0; i < numargs; i++)
  {
    std::string name; // can be empty

    AVSValue v = args[1][i];
    // ["name", value] support
    if (v.IsArray()) {
      if (v.ArraySize() != 2 || !v[0].IsString())
        env->ThrowError("Format: for key-value lookup parameter must be in [\"name\", value] array format");
      name = v[0].AsString();
      v = v[1];
    }
    // gather only values, not the final formatted result strings
    // formatting is done later (optional specifiers)
    sv.push_back(std::make_pair(name, v));
  }

  size_t supplied_params_count = sv.size();

  size_t len = format.size();
  size_t i = 0;
  bool in_parenthesis = false;
  std::string ss;
  size_t last_pos = 0;
  std::string last_param_section;

  size_t param_counter = 0;

  while (i < len) {
    if (!in_parenthesis) {
      size_t x = format.find_first_of('{', last_pos);
      // }} can appear only when escaped
      size_t cx = format.find_first_of('}', last_pos);
      if (cx != std::string::npos && cx < x)
      {
        if (cx + 1 < len && format[cx + 1] == '}') // }} escaped
        {
          ss += format.substr(last_pos, cx - last_pos + 1);
          last_pos = cx + 2;
          i = last_pos;
          continue;
        }
        env->ThrowError("Format: unbalanced curly bracket at position %zu", cx);
      }

      if (x == std::string::npos) // { not found
      {
        ss += format.substr(last_pos); // copy rest
        break;
      }
      else if (x + 1 < len && format[x + 1] == '{') // {{ escaped
      {
        ss += format.substr(last_pos, x - last_pos + 1);
        last_pos = x + 2;
        i = last_pos;
      }
      else {
        // found {, not escaped
        ss += format.substr(last_pos, x - last_pos);
        last_pos = x + 1; // points to after the {
        i = last_pos;
        in_parenthesis = true;
      }
      continue;
    } // end of not-in-bracket-mode

    // in-curly-bracket: search for the closing bracket

    size_t x = format.find_first_of('}', last_pos);
    if (x == std::string::npos) // not found, will throw error outside
      break;

    last_param_section = format.substr(last_pos, x - last_pos); // name, order number or empty
    // optional format specification after ':' e.g. {:.2f} {0:x} {name:05d}
    std::string spec;
    const size_t colon = last_param_section.find(':');
    if (colon != std::string::npos) {
      spec = last_param_section.substr(colon + 1);
      last_param_section.erase(colon);
    }

    if (last_param_section.empty()) {
      // simple {}, insert next parameter, consume one from the list
      // in c++20 you cannot mix
      if (param_counter >= supplied_params_count)
        env->ThrowError("Format: more parameter sections than parameters supplied");
      ss += value_to_text(sv[param_counter++].second, spec);
    }
    else {
      // name or number

      bool validName = true;
      // check for a valid identifier name
      auto ch = last_param_section[0];
      if (!isAlphaUnderscore(ch))
        validName = false;
      else {
        for (size_t i = 1; i < last_param_section.length(); i++) {
          const char ch = last_param_section[i];
          if (!isAlphaNumUnderscore(ch)) {
            validName = false;
            break;
          }
        }
      }

      if (!validName) {
        // valid number like {2} to index parameters
        int index;
        try {
          // string -> integer
          index = std::stoi(last_param_section);
        }
        catch (...) {
          env->ThrowError("Format: invalid parameter specifier: \"%s\".", last_param_section.c_str());
        }

        if (index < 0 || index >= (int)supplied_params_count)
          env->ThrowError("Format: parameter index is out of range: %d", index);

        ss += value_to_text(sv[index].second, spec);
      }
      else {
        // find among the named parameters
        auto it = std::find_if(sv.begin(), sv.end(),
          [&last_param_section](const std::pair<std::string, AVSValue>& element) { return element.first == last_param_section; });
        if (it != sv.end())
          ss += value_to_text(it->second, spec); // name was found
        else {
          // last resort: variable with the given name
          AVSValue v;
          if (!env->GetVarTry(last_param_section.c_str(), &v))
            env->ThrowError("Format: no parameter or variable found with name \"%s\".", last_param_section.c_str());

          ss += value_to_text(v, spec);
        }
      }
    }

    last_pos = x + 1;
    i = last_pos;
    in_parenthesis = false;
  }

  if(in_parenthesis)
    env->ThrowError("Format: unclosed curly bracket");

  return env->SaveString(ss.c_str());
}

AVSValue Func(AVSValue args, void*, IScriptEnvironment*) { return args[0]; }

AVSValue IsBool(AVSValue args, void*, IScriptEnvironment*) {  return args[0].IsBool(); }
AVSValue IsInt(AVSValue args, void*, IScriptEnvironment*) {  return args[0].IsInt(); }
AVSValue IsLongStrict(AVSValue args, void*, IScriptEnvironment*) { return args[0].IsLongStrict(); }
AVSValue IsFloat(AVSValue args, void*, IScriptEnvironment*) {  return args[0].IsFloat(); }
AVSValue IsFloatfStrict(AVSValue args, void*, IScriptEnvironment*) { return args[0].IsFloatfStrict(); }
AVSValue IsString(AVSValue args, void*, IScriptEnvironment*) {  return args[0].IsString(); }
AVSValue IsClip(AVSValue args, void*, IScriptEnvironment*) {  return args[0].IsClip(); }
AVSValue IsFunction(AVSValue args, void*, IScriptEnvironment*) { return args[0].IsFunction(); }
AVSValue Defined(AVSValue args, void*, IScriptEnvironment*) {  return args[0].Defined(); }

const char* GetAVSTypeName(AVSValue value) {
  if (value.IsClip())
    return "clip";
  else if (value.IsBool())
    return "bool";
  else if (value.IsLongStrict()) // must be before IsInt
    return "long";
  else if (value.IsInt())
    return "int";
  else if (value.IsFloatfStrict()) // before IsFloat
    return "float";
  else if (value.IsFloat())
    return "double";
  else if (value.IsString())
    return "string";
  else if (value.IsArray())
    return "array";
  else if (value.IsFunction())
    return "function";
  else if (!value.Defined())
    return "undefined value";
  else
    return "unknown type";
}

AVSValue TypeName(AVSValue args, void*, IScriptEnvironment*) { return GetAVSTypeName(args[0]); }

AVSValue Default(AVSValue args, void*, IScriptEnvironment*) {  return args[0].Defined() ? args[0] : args[1]; }

static float find_next_valid_float(const double version) {
  float version_f = static_cast<float>(version);
  const float initial_value = version_f;
  // float epsilon = std::nextafterf(version_f, INFINITY) - version_f;
  int steps = 0;

  while (version_f < version) {
    version_f = std::nextafterf(version_f, INFINITY);
    steps++;

    // Safety check to prevent infinite loops
    if (steps > 1000000) {
      // std::cout << "Too many steps required, possible overflow\n";
      version_f = initial_value;
      break;
    }
  }
  return version_f;
}

AVSValue VersionNumber(AVSValue args, void*, IScriptEnvironment*) {
  const double VersionToReturn = AVS_VERSION; // consider upgrading
  float VersionToReturnf = find_next_valid_float(VersionToReturn);
  return VersionToReturnf;
  // A typical transition, when - even in Avisynth+ - we return 2.6f here.
  // From 3.7.4 script constants are of 64-bit double precision, and 
  // the very popular IsAvs26 = VersionNumber() >= 2.6 will fail, since
  // 2.6f < 2.6, (double)(float)2.6 is 2.5999999046. Arrrgh.
  // 2.6 cannot be exactly specified as a floating point number and has
  // differently rounded values in float and in double.
  // Thus we start increasing the float value with the smallest available steps, 
  // until the comparison will be fine.
  // Prior to interface version 11, Avisynth supported only 32-bit floating-point data (float), not 64-bit (double).
  // To maintain compatibility (old plugins get this value as 32 bit float), this return 
  // value must remain a 32-bit float.
}

AVSValue VersionString(AVSValue args, void*, IScriptEnvironment*) {  return AVS_FULLVERSION; }
AVSValue IsVersionOrGreater(AVSValue args, void*, IScriptEnvironment* env)
{
  if (!args[0].Defined() || !args[1].Defined()) {
    env->ThrowError("IsVersionOrGreater error: at least two parameters (majorVersion, minorVersion) required!");
  }

    // true when current version is at least the same or greater than the given three-part version
  const int majorVersion = args[0].AsInt(0);
  const int minorVersion = args[1].AsInt(0);
  const int bugfixVersion = args[2].AsInt(0);
  if (majorVersion != AVS_MAJOR_VER) return majorVersion < AVS_MAJOR_VER;
  if (minorVersion != AVS_MINOR_VER) return minorVersion < AVS_MINOR_VER;
  return bugfixVersion <= AVS_BUGFIX_VER;
}

AVSValue Frac(AVSValue args, void*, IScriptEnvironment*) {
  if (args[0].IsInt()) return 0.0;
  const double x = args[0].AsFloat();
  const double result = x - std::trunc(x); // no int64 overflow on big values
  if (args[0].IsFloatfStrict()) // keep 32 bit float type, like Min, Max
    return (float)result;
  return result;
}

AVSValue Int(AVSValue args, void*, IScriptEnvironment* env) {
  if (args[0].IsLongStrict()) return args[0].AsLong();
  if (args[0].IsInt()) return args[0].AsInt();

  return IntOrLong(DoubleToInt64(std::trunc(args[0].AsFloat()), "Int", env));
}

// Always 32 bit: wraps around like for integer input, IntI(x) == IntI(Long(x))
AVSValue IntI(AVSValue args, void*, IScriptEnvironment* env) {
  if (args[0].IsInt()) return static_cast<int>(args[0].AsLong());

  return static_cast<int>(DoubleToInt64(std::trunc(args[0].AsFloat()), "IntI", env));
}

AVSValue Long(AVSValue args, void*, IScriptEnvironment* env) {
  if (args[0].IsInt()) return args[0].AsLong();

  return DoubleToInt64(std::trunc(args[0].AsFloat()), "Long", env);
}

AVSValue Float(AVSValue args, void*, IScriptEnvironment*) {
  if (args[0].IsInt())
    return (double)args[0].AsLong();
  if(args[0].IsFloatfStrict())
    return args[0].AsFloatf();
  return args[0].AsFloat();
}

// Always to 64 bit double
AVSValue Double(AVSValue args, void*, IScriptEnvironment*) {
  return args[0].AsFloat();
}

// Always to 32 bit float
AVSValue Floatf(AVSValue args, void*, IScriptEnvironment*) {
  return args[0].AsFloatf();
}

AVSValue Value(AVSValue args, void*, IScriptEnvironment*) { return strtod_c(args[0].AsString()); } // '.' regardless of the locale

AVSValue HexValue(AVSValue args, void*, IScriptEnvironment*)
{
  // Added optional pos arg default = 1, start position in string of the HexString, 1 denotes the string beginning.
  // Will return 0 if error in 'pos' ie if pos is less than 1 or greater than string length.
  const char* str = args[0].AsString();
  int64_t pos = args[1].AsLong(1) - 1; // start is pos 1
  size_t sz = strlen(str);
  if (pos < 0 || static_cast<size_t>(pos) >= sz)
    return 0;
  str += pos;
  char* stopstring;
  unsigned long result = strtoul(str, &stopstring, 16);
  // keep int range, FFFFFFFF is negative - compatibility, see HexValue64
  return (int)(result);
}

// new in v11
AVSValue HexValue64(AVSValue args, void*, IScriptEnvironment*)
{
  // Added optional pos arg default = 1, start position in string of the HexString, 1 denotes the string beginning.
  // Will return 0 if error in 'pos' ie if pos is less than 1 or greater than string length.
  const char* str = args[0].AsString();
  int64_t pos = args[1].AsLong(1) - 1; // start is pos 1
  size_t sz = strlen(str);
  if (pos < 0 || static_cast<size_t>(pos) >= sz)
    return 0;
  str += pos;
  char* stopstring;
  // v11: strtoul --> strtoull to 64 bit results long long
  unsigned long long result = strtoull(str, &stopstring, 16);
  // FFFFFFFF is positive
  return static_cast<int64_t>(result);
}

AVSValue AvsMin(AVSValue args, void*, IScriptEnvironment* env)
{
  bool isInt = true;
  bool isFloat32 = true;

  const int n = args[0].ArraySize();
  if (n < 2) env->ThrowError("Too few arguments for Min");

  // If all numbers are Ints return an Int
  for (int i = 0; i < n; i++)
    if (!args[0][i].IsInt()) {
      isInt = false;
      break;
    }

  // v11: If all numbers are 32 bit floats return real float instead of double
  for (int i = 0; i < n; i++)
    if (!args[0][i].IsFloatfStrict()) {
      isFloat32 = false;
      break;
    }

  if (isInt) {
    int64_t V = args[0][0].AsLong();
    for (int i = 1; i < n; i++)
      V = min(V, args[0][i].AsLong());
    // keep the smaller type
    if (V >= INT_MIN && V <= INT_MAX)
      return (int)V;
    return V;
  }
  else {
    double V = args[0][0].AsFloat();
    for (int i = 1; i < n; i++)
      V = min(V, args[0][i].AsFloat());
    if (isFloat32)
      return (float)V;
    return V;
  }
}

AVSValue AvsMax(AVSValue args, void*, IScriptEnvironment* env)
{
  bool isInt = true;
  bool isFloat32 = true;

  const int n = args[0].ArraySize();
  if (n < 2) env->ThrowError("Too few arguments for Max");

  // If all numbers are Ints return an Int
  for (int i = 0; i < n; i++)
    if (!args[0][i].IsInt()) {
      isInt = false;
      break;
    }

  // v11: If all numbers are 32 bit floats return real float instead of double
  for (int i = 0; i < n; i++)
    if (!args[0][i].IsFloatfStrict()) {
      isFloat32 = false;
      break;
    }

  if (isInt) {
    int64_t V = args[0][0].AsLong();
    for (int i = 1; i < n; i++)
      V = max(V, args[0][i].AsLong());
    // keep the smaller type
    if (V >= INT_MIN && V <= INT_MAX)
      return (int)V;
    return V;
  }
  else {
    double V = args[0][0].AsFloat();
    for (int i = 1; i < n; i++)
      V = max(V, args[0][i].AsFloat());
    if (isFloat32)
      return (float)V;
    return V;
  }
}

// The "AddAutoloadDir" script function allows supplying a UTF-8 directory path
// even when the system code page is ANSI.
// On Windows the Avisynth script typically treats string parameters as ANSI
// by default, unless we force the interpretation with an optional bool utf8 = true.
// The directory parameter is converted from ANSI to UTF-8 internally before calling
// the interface API. This behavior depends on the IScriptEnvironment2 (development)
// interface, which provides an AddAutoloadDir method that requires now UTF-8 paths.
AVSValue AddAutoloadDir (AVSValue args, void*, IScriptEnvironment* env)
{
  IScriptEnvironment2 *env2 = static_cast<IScriptEnvironment2*>(env);
  const bool utf8 = args[2].AsBool(false); // default ANSI on Windows, n/a (see charToUtf8) on other OSes
  auto dir_utf8 = charToUtf8(args[0].AsString(), utf8); // takes care of ANSI to UTF8 conversion on Windows if needed
  env2->AddAutoloadDir(dir_utf8.c_str(), args[1].AsBool(true));

  return AVSValue();
}

AVSValue ClearAutoloadDirs (AVSValue args, void*, IScriptEnvironment* env)
{
  IScriptEnvironment2 *env2 = static_cast<IScriptEnvironment2*>(env);
  env2->ClearAutoloadDirs();
  return AVSValue();
}

// One name per line, exactly as registered by the autoloaded plugins (not the space separated $PluginFunctions$)
AVSValue ListAutoloadedFunctions(AVSValue args, void*, IScriptEnvironment* env)
{
  InternalEnvironment* envi = static_cast<InternalEnvironment*>(env);
  const char* names = envi->ListAutoloadedFunctions(); // internally uses SaveString
#if defined(AVS_WINDOWS)
  const bool utf8 = args[0].AsBool(false);
  if (!utf8)
    return AVSValue(env->SaveString(Utf8ToAnsi(names).c_str())); // ANSI request: '?' for characters not in the code page
#endif
  return AVSValue(names);
}

AVSValue ListAutoloadDirs(AVSValue args, void*, IScriptEnvironment* env)
{
  InternalEnvironment* envi = static_cast<InternalEnvironment*>(env);
  const char* AutoLoadDirs = envi->ListAutoloadDirs(); // internally uses SaveString
#if defined(AVS_WINDOWS)
  const bool utf8 = args[0].AsBool(false); // default ANSI on Windows, n/a on other OSes
  if (!utf8) {
    // On Windows the environment uses ANSI by default. When the caller requests ANSI
    // (utf8 == false), convert the internally stored UTF-8 string to ANSI before returning.
    // Characters that cannot be represented in ANSI will be replaced with '?'.
    return AVSValue(env->SaveString(Utf8ToAnsi(AutoLoadDirs).c_str())); // New SaveString needed.
  }
#endif
  return AVSValue(AutoLoadDirs);
}


AVSValue AutoloadPlugins (AVSValue args, void*, IScriptEnvironment* env)
{
  IScriptEnvironment2 *env2 = static_cast<IScriptEnvironment2*>(env);
  env2->AutoloadPlugins();
  return AVSValue();
}

AVSValue FunctionExists (AVSValue args, void*, IScriptEnvironment* env)
{
  return env->FunctionExists(args[0].AsString());
}

AVSValue InternalFunctionExists (AVSValue args, void*, IScriptEnvironment* env)
{
  IScriptEnvironment2 *env2 = static_cast<IScriptEnvironment2*>(env);
  return env2->InternalFunctionExists(args[0].AsString());
}

AVSValue SetFilterMTMode (AVSValue args, void*, IScriptEnvironment* env)
{
  IScriptEnvironment2 *env2 = static_cast<IScriptEnvironment2*>(env);
  env2->SetFilterMTMode(args[0].AsString(), (MtMode)args[1].AsInt(), args[2].AsBool(false));
  return AVSValue();
}

AVSValue SetLogParams(AVSValue args, void*, IScriptEnvironment* env)
{
    const char* target = args[0].AsString("stderr");
    const int level = args[1].AsInt(LOGLEVEL_INFO);
    const bool utf8 = args[2].AsBool(false); // file name in UTF-8 (Windows); given true in a UTF-8 script

    InternalEnvironment *envi = static_cast<InternalEnvironment*>(env);
    envi->SetLogParams(target, level, utf8);
    return AVSValue();
}

AVSValue LogMsg(AVSValue args, void*, IScriptEnvironment* env)
{
    if ((args.ArraySize() != 2) || !args[0].IsString() || !args[1].IsInt())
    {
        env->ThrowError("Invalid parameters to Log() function.");
    }
    else
    {
        InternalEnvironment *envi = static_cast<InternalEnvironment*>(env);
        envi->LogMsg(args[1].AsInt(), args[0].AsString());
    }
    return AVSValue();
}

AVSValue SetCacheMode(AVSValue args, void*, IScriptEnvironment* env)
{
  InternalEnvironment *envI = static_cast<InternalEnvironment*>(env);
  envI->SetCacheMode((CacheMode)args[0].AsInt());
  return AVSValue();
}

AVSValue SetDeviceOpt(AVSValue args, void*, IScriptEnvironment* env)
{
    InternalEnvironment *envI = static_cast<InternalEnvironment*>(env);
    envI->SetDeviceOpt((DeviceOpt)args[0].AsInt(), args[1].AsInt(0));
    return AVSValue();
}

AVSValue SetFilterProp(AVSValue args, void*, IScriptEnvironment* env)
{
  InternalEnvironment* envi = static_cast<InternalEnvironment*>(env);

  // 3+1-arg: "ss.[mode]i"
  // 5+1-arg: "ss.s.[mode]i":
  // arg3 exists and is string or integer/undefined
  if (args[3].IsString()) {
    // 5+1-arg conditional form matched by "ss.s.[mode]i":
    //   SetFilterProp(filter, param_name, param_match, prop_key, prop_value [, mode])
    // Inject prop_key=prop_value only when the named call arg 'param_name' equals param_match.
    const AVSValue& param_match = args[2];
    // param_match may be a scalar (int/float/bool/string) or an array of scalars (aliases)
    if (param_match.IsArray()) {
      for (int j = 0; j < param_match.ArraySize(); ++j) {
        const AVSValue& elem = param_match[j];
        if (!elem.IsInt() && !elem.IsFloat() && !elem.IsString() && !elem.IsBool())
          env->ThrowError("SetFilterProp: alias array element %d must be int, float, bool, or string", j);
      }
    } else if (!param_match.IsInt() && !param_match.IsFloat() && !param_match.IsString() && !param_match.IsBool()) {
      env->ThrowError("SetFilterProp: condition value must be int, float, bool, string, "
                      "or an array of those");
    }
    const AVSValue& prop_value = args[4];
    if (prop_value.Defined() &&
        !prop_value.IsInt() && !prop_value.IsFloat() && !prop_value.IsString() &&
        !prop_value.IsBool() && !prop_value.IsFunction())
      env->ThrowError("SetFilterProp: property value (arg 5) must be int, float, bool, string, or function");
    // Frame properties have no bool type: convert bool value to int 0/1
    AVSValue stored_value = prop_value;
    if (stored_value.IsBool())
      stored_value = AVSValue(stored_value.AsBool() ? 1 : 0);
    const int mode = args[5].AsInt(AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
    envi->SetFilterPropConditional(args[0].AsString(), args[1].AsString(), param_match,
                                   args[3].AsString(), stored_value, mode);
  } else {
    // 3-arg simple form matched by "ss.[mode]i":
    //   SetFilterProp(filter, prop_key, value [, mode])
    const int mode = args[3].AsInt(AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
    AVSValue val = args[2];
    if (val.Defined() && !val.IsInt() && !val.IsFloat() && !val.IsString() && !val.IsBool() && !val.IsFunction())
      env->ThrowError("SetFilterProp: property value must be int, float, bool, string, function, or undefined()");
    // Frame properties have no bool type: convert bool to int 0/1
    if (val.IsBool())
      val = AVSValue(val.AsBool() ? 1 : 0);
    envi->SetFilterProp(args[0].AsString(), args[1].AsString(), val, mode);
  }
  return AVSValue();
}

AVSValue GetFilterProps(AVSValue args, void*, IScriptEnvironment* env)
{
  InternalEnvironment* envi = static_cast<InternalEnvironment*>(env);
  return AVSValue(envi->GetFilterProps());
}

AVSValue SetFilterPropPassthrough(AVSValue args, void*, IScriptEnvironment* env)
{
  InternalEnvironment* envi = static_cast<InternalEnvironment*>(env);
  envi->SetFilterPropPassthrough(args[0].AsString());
  return AVSValue();
}

// Neo style
AVSValue SetMemoryMax(AVSValue args, void*, IScriptEnvironment* env)
{
  int memMax = args[0].AsInt(0);
  int deviceType = args[1].AsInt(0);
  int deviceIndex = args[2].AsInt(0);

  if (deviceType == 0 || deviceType == DEV_TYPE_CPU) {
    return env->SetMemoryMax(memMax);
  }

  InternalEnvironment *envI = static_cast<InternalEnvironment*>(env);
  return envI->SetMemoryMax((AvsDeviceType)deviceType, deviceIndex, memMax);
}

AVSValue SetMaxCPU(AVSValue args, void*, IScriptEnvironment* env)
{
  InternalEnvironment* envI = static_cast<InternalEnvironment*>(env);
  envI->SetMaxCPU(args[0].AsString());
  return AVSValue();
}

AVSValue IsY(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsY(); }
AVSValue Is420(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).Is420(); }
AVSValue Is422(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).Is422(); }
AVSValue Is444(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).Is444(); }
AVSValue IsRGB48(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsRGB48(); }
AVSValue IsRGB64(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsRGB64(); }
AVSValue ComponentSize(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).ComponentSize(); }
AVSValue BitsPerComponent(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).BitsPerComponent(); }
AVSValue IsYUVA(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsYUVA(); }
AVSValue IsPlanarRGB(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsPlanarRGB(); }
AVSValue IsPlanarRGBA(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsPlanarRGBA(); }
AVSValue NumComponents(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).NumComponents(); }
AVSValue HasAlpha(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsPlanarRGBA() || VI(args[0]).IsYUVA() || VI(args[0]).IsRGB32() || VI(args[0]).IsRGB64(); }
AVSValue IsPackedRGB(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).IsRGB24() || VI(args[0]).IsRGB32() || VI(args[0]).IsRGB48() || VI(args[0]).IsRGB64(); }
AVSValue IsVideoFloat(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).BitsPerComponent() == 32; }

// helper for GetProcessInfo
static int ProcessType() {
#define PROCESS_UNKNOWN  -1
#define PROCESS_32_ON_32 0
#define PROCESS_32_ON_64 1
#define PROCESS_64_ON_64 2

  if constexpr(sizeof(void*) == 8)
    return PROCESS_64_ON_64;
#ifdef AVS_WINDOWS
  else {
    // IsWow64Process is not available on all supported versions of Windows.
    // Use GetModuleHandle to get a handle to the DLL that contains the function
    // and GetProcAddress to get a pointer to the function if available.

    BOOL bWoW64Process = FALSE;
    typedef bool(WINAPI *LPFN_ISWOW64PROCESS) (HANDLE, PBOOL);
    LPFN_ISWOW64PROCESS fnIsWow64Process;
    HMODULE hKernel32 = GetModuleHandle("kernel32.dll");
    if (hKernel32 == NULL)
      return PROCESS_UNKNOWN;

    fnIsWow64Process = (LPFN_ISWOW64PROCESS)GetProcAddress(hKernel32, "IsWow64Process");
    if (fnIsWow64Process != NULL)
      fnIsWow64Process(GetCurrentProcess(), &bWoW64Process);
    else
      return PROCESS_UNKNOWN;

    if (bWoW64Process)
      return PROCESS_32_ON_64; //WoW64

    return PROCESS_32_ON_32;
  }
#endif
}

AVSValue GetProcessInfo(AVSValue args, void*, IScriptEnvironment* env)
{
  int infoType = args[0].AsInt(0);
  if (infoType < 0 || infoType > 1)
    env->ThrowError("GetProcessInfo: type must be 0 or 1");
  if (infoType == 0) {
    return sizeof(void *) == 8 ? 64 : 32;
  }
  // infoType == 1
  return ProcessType();
}

#ifdef AVS_WINDOWS
AVSValue StrToUtf8(AVSValue args, void*, IScriptEnvironment* env) {
  const char *source = args[0].AsString();
  // in two steps: Ansi -> WideChar -> Utf8
  auto wsource = AnsiToWideCharACP(source);
  // wide -> utf8
  auto source_utf8 = WideCharToUtf8(wsource.get());
  AVSValue ret = env->SaveString(source_utf8.get());
  return ret;
}

AVSValue StrFromUtf8(AVSValue args, void*, IScriptEnvironment* env) {
  const char *source_utf8 = args[0].AsString();
  // in two steps: Utf8 -> WideChar -> Ansi
  auto wsource = Utf8ToWideChar(source_utf8);
  // wide -> ansi
  auto source_ansi = WideCharToAnsiACP(wsource.get());
  AVSValue ret = env->SaveString(source_ansi.get());
  return ret;
}
#endif


AVSValue IsFloatUvZeroBased(AVSValue args, void*, IScriptEnvironment*)
{
#ifdef FLOAT_CHROMA_IS_HALF_CENTERED
  return false;
#else
  return true;
#endif
}

AVSValue BuildPixelType(AVSValue args, void*, IScriptEnvironment* env)
{
  //  { "BuildPixelType", BUILTIN_FUNC_PREFIX, "[family]s[bits].[chroma]i[compat]b[oldnames]b[sample_clip]c", BuildPixelType }, // 180517-
  // family: YUV, YUVA, RGB, RGBA, Y, YA
  // bits: 8, 10, 12, 14, 16, 32 (int); 16.0 for 16 bit float, 32.0 is the same as 32 (V15)
  // chroma: for YUV(A) 420,422,444,411,440,410. Ignored for RGB(A), Y and YA
  // compat (default false): returns packed rgb formats for 8/16 bits (RGB default: planar RGB)
  // oldnames (default false): returns YV12/YV16/YV24/YV411/YUV9 instead of
  // YUV420P8/YUV422P8/YUV444P8/YUV411P8/YUV410P8 (no legacy short name for YUV440)
  // sample_clip: when supported, its format is overridden by specified parameters (e.g. only change bits=10)

  const bool hasTemplate = args[5].Defined();

  if (!args[0].Defined() && !hasTemplate)
    env->ThrowError("BuildPixelType error: no color space 'family' or template 'sample_clip' specified");
  if (!args[1].Defined() && !hasTemplate)
    env->ThrowError("BuildPixelType error: no 'bits' or  template 'sample_clip' specified");

  std::string family;
  if (!args[0].Defined() && hasTemplate) {
    // no family parameter: use template
    VideoInfo const &vi = args[5].AsClip()->GetVideoInfo();
    if (vi.IsY()) // Must be checked before IsYUV
      family = "Y";
    else if (vi.IsYA()) // Must be checked before IsYUVA
      family = "YA";
    else if (vi.IsPlanar()) {
      if (vi.IsYUV())
        family = "YUV";
      else if (vi.IsYUVA())
        family = "YUVA";
      else if (vi.IsPlanarRGB())
        family = "RGB";
      else if (vi.IsPlanarRGBA())
        family = "RGBA";
      else
        env->ThrowError("BuildPixelType error: invalid sample_clip format");
    }
    else if (vi.IsRGB24() || vi.IsRGB48())
      family = "RGB";
    else if (vi.IsRGB32() || vi.IsRGB64())
      family = "RGBA";
    else
      env->ThrowError("BuildPixelType error: invalid sample_clip format");
  }
  else {
    family = args[0].AsString();
    for (auto & c : family) c = asciiToUpper(c); // uppercase input string
  }

  const bool isYUV = family == "YUV";
  const bool isYUVA = family == "YUVA";
  const bool isRGB = family == "RGB";
  const bool isRGBA = family == "RGBA";
  const bool isY = family == "Y";
  const bool isYA = family == "YA";

  if(!isYUV && !isYUVA && !isRGB && !isRGBA && !isY && !isYA)
    env->ThrowError("BuildPixelType error: wrong 'family'.", family.c_str());

  int bits;
  bool float16 = false;
  if (!args[1].Defined() && hasTemplate) {
    // no bits parameter: get it from template sample_clip
    const VideoInfo& vi_t = args[5].AsClip()->GetVideoInfo();
    bits = vi_t.BitsPerComponent();
    float16 = vi_t.IsFloat16();
  } else {
    bits = GetBitsArg(args[1], "BuildPixelType", &float16, env);
  }

  if (bits != 8 && bits != 10 && bits != 12 && bits != 14 && bits != 16 && bits != 32)
    env->ThrowError("BuildPixelType error: 'bits'=%d is not valid.", bits);

  int chroma;

  if (isYUV || isYUVA) {
    if (!args[2].Defined() && hasTemplate) {
      // no chroma parameter: subsampling from template clip
      VideoInfo const &vi = args[5].AsClip()->GetVideoInfo();
      const int hs = vi.GetPlaneWidthSubsampling(PLANAR_U);
      const int vs = vi.GetPlaneHeightSubsampling(PLANAR_U);
      if (hs == 0 && vs == 0) chroma = 444;
      else if (hs == 1 && vs == 0) chroma = 422;
      else if (hs == 1 && vs == 1) chroma = 420;
      else if (hs == 2 && vs == 0) chroma = 411;
      else if (hs == 0 && vs == 1) chroma = 440;
      else if (hs == 2 && vs == 2) chroma = 410;
      else
        env->ThrowError("BuildPixelType error: sample_clip has invalid chroma subsampling.");
    }
    else {
      chroma = args[2].AsInt(444);
    }
  }
  else {
    chroma = 444; // n/a
  }

  if(chroma != 444 && chroma != 422 && chroma != 420 && chroma != 411 && chroma != 440 && chroma != 410)
    env->ThrowError("BuildPixelType error: 'chroma' must be 444, 422, 420, 411, 440 or 410.");

  // packed RGB compatibility formats only for RGB(A)
  const bool compat = isRGB || isRGBA ? args[3].AsBool(false) : false;

  // e.g. return YV12 instead of YUV420P8
  const bool oldNames = args[4].AsBool(false);

  if(compat && ((bits != 8 && bits != 16) || float16))
    env->ThrowError("BuildPixelType error: 'compat'=true requires bits=8 or 16 (integer) for RGB(A).");

  if (compat) {
    if (isRGB && bits == 8)
      return "RGB24";
    if (isRGB && bits == 16)
      return "RGB48";
    if (isRGBA && bits == 8)
      return "RGB32";
    return "RGB64"; // RGBA, bits==16
  }

  std::string format;

  if (isYUV || isYUVA || isY || isYA)
    format = family;
  else if (isRGB)
    format = "RGBP";
  else if (isRGBA)
    format = "RGBAP";

  if (isYUV || isYUVA) {
    if (chroma == 444)
      format += "444";
    else if(chroma == 422)
      format += "422";
    else if (chroma == 420)
      format += "420";
    else if (chroma == 411)
      format += "411";
    else if (chroma == 440)
      format += "440";
    else if (chroma == 410)
      format += "410";

    format = format + "P";
  }

  if (bits == 32)
    format += (isY ? "32" : "S"); // no "YS", only "Y32", though the alias exists
  else if (float16)
    format += "H"; // YUV420PH, RGBPH, YH, YAH
  else
    format = format + std::to_string(bits);

  if (oldNames) {
    if (format == "YUV420" || format == "YUV420P8") format = "YV12";
    else if (format == "YUV422" || format == "YUV422P8") format = "YV16";
    else if (format == "YUV444" || format == "YUV444P8") format = "YV24";
    else if (format == "YUV411" || format == "YUV411P8") format = "YV411";
    else if (format == "YUV410" || format == "YUV410P8") format = "YUV9";
    // no legacy short name for YUV440
  }

  return env->SaveString(format.c_str());
}

AVSValue VarExist(AVSValue args, void*, IScriptEnvironment* env)
{
  const char *name = args[0].AsString();
  int len = (int)strlen(name);

  bool validName = true;
  // check for a valid identifier name
  if (!isAlphaUnderscore(*name))
    validName = false;
  else {
    for (int i = 1; i < len; i++) {
      const char ch = name[i];
      if (!isAlphaNumUnderscore(ch)) {
        validName = false;
        break;
      }
    }
  }

  if (!validName)
    env->ThrowError("VarExist: invalid variable name");

  AVSValue result;
  return (env->GetVarTry(name, &result)); // true if exists
}


AVSValue ArrayCreate(AVSValue args, void*, IScriptEnvironment* env)
{
    return args[0];
}

AVSValue IsArray(AVSValue args, void*, IScriptEnvironment* env) { return args[0].IsArray(); }

// The [key, value] pair of a dictionary style array (case insensitive key match), -1 if not found.
// { {"a", element1}, { "b", element2 }, etc..}
static int ArrayFindKey(const AVSValue& dict, const char* tag, IScriptEnvironment* env)
{
  const int size = dict.ArraySize();
  for (int i = 0; i < size; i++)
  {
    const AVSValue& currentTagValue = dict[i]; // two elements e.g. { "b", element2 }
    if (!currentTagValue.IsArray())
      env->ThrowError("ArrayGet: Array must contain array[string, any] elements for dictionary lookup");
    if (currentTagValue.ArraySize() < 2)
      env->ThrowError("ArrayGet: Internal array must have at least two elements (tag, value)");
    const AVSValue& currentTag = currentTagValue[0];
    if (currentTag.IsString() && !lstrcmpi(currentTag.AsString(), tag))
      return i;
  }
  return -1;
}

AVSValue ArrayGet(AVSValue args, void*, IScriptEnvironment* env)
{
  // signatures .s, .i+ and ..+
  // parameters: [0] array to index; [1] a string, or one or more indexes: integers or strings (key lookup)
  // Walks by reference, only the result is copied.
  if (!args[0].IsArray())
    env->ThrowError("ArrayGet: array type required.");
  if (args[1].IsString()) {
    // associative search, linear and case insensitive
    const int found = ArrayFindKey(args[0], args[1].AsString(), env);
    return found < 0 ? AVSValue() : args[0][found][1]; // undefined if not found
  }
  else if (args[1].IsArray()) {
    // array, even is only a single index is used
    const AVSValue& indexes = args[1];
    const AVSValue* currentValue = &args[0];
    int index_count = indexes.ArraySize(); // array of parameters. a[1,2] -> [1,2]
    if (index_count == 0)
      env->ThrowError("ArrayGet: no index specified");
    for (int i = 0; i < index_count; i++)
    {
      if (!currentValue->IsArray())
        env->ThrowError("ArrayGet: not an array. Index=%d", i);
      if (indexes[i].IsString()) {
        const int found = ArrayFindKey(*currentValue, indexes[i].AsString(), env);
        if (found < 0) {
          if (i == index_count - 1)
            return AVSValue(); // undefined if not found, as ArrayGet(a, "key")
          env->ThrowError("ArrayGet: key \"%s\" not found. Problematic index count: %d", indexes[i].AsString(), i + 1);
        }
        currentValue = &(*currentValue)[found][1];
        continue;
      }
      if (!indexes[i].IsInt())
        env->ThrowError("ArrayGet: Invalid array index, must be integer or string. Problematic index count: %d", i + 1);
      int currentIndex = indexes[i].AsInt();
      if (currentIndex < 0 || currentIndex >= currentValue->ArraySize())
        env->ThrowError("ArrayGet: Array index out of range. Problematic index count: %d", i + 1);
      currentValue = &(*currentValue)[currentIndex];
    }
    return *currentValue;
  }
  env->ThrowError("ArrayGet: Invalid array index, must be integer or string, or comma separated integers");
  // unreachable, but to avoid compiler warning
  return AVSValue(); // undefined
}

AVSValue ArrayIndexOf(AVSValue args, void*, IScriptEnvironment* env)
{
  // signature .s
  // parameters: [0] dictionary style array to search; [1] key (case insensitive)
  // { {"a", element1}, { "b", element2 }, etc..}
  if (!args[0].IsArray())
    env->ThrowError("ArrayIndexOf: array type required.");
  const int size = args[0].ArraySize();
  const char* tag = args[1].AsString();
  for (int i = 0; i < size; i++)
  {
    AVSValue currentTagValue = args[0][i]; // must be a key-value pair with two elements e.g. { "b", element2 }
    if (!currentTagValue.IsArray())
      env->ThrowError("ArrayIndexOf: Array must contain array[string, any] elements for dictionary lookup");
    if (currentTagValue.ArraySize() < 2)
      env->ThrowError("ArrayIndexOf: Internal array must have at least two elements (tag, value)");
    AVSValue currentTag = currentTagValue[0];
    if (currentTag.IsString() && !lstrcmpi(currentTag.AsString(), tag))
      return i;
  }
  return -1; // not found
}

AVSValue ArraySize(AVSValue args, void*, IScriptEnvironment* env)
{
  // func signature: "."
  if (!args[0].IsArray())
    env->ThrowError("ArraySize: parameter must be an array");
  return args[0].ArraySize();
}

AVSValue ArrayIns(AVSValue args, void* user_data, IScriptEnvironment* env)
{
  int mode = (int)(intptr_t)user_data;
  enum ArrayMode {
    INSERT = 0,
    APPEND = 1,
    REPLACE = 2,
    DEL = 3
  };
  // signature .. and ..i
  // parameters:
  // [0] array to modify;
  // [1] element to insert (ArrayAdd, ArrayIns and ArraySet) [2] inserting index(es) (ArrayIns, ArraySet)
  // or [1] delete index(es) ArrayDel

  const char* funcname = mode == DEL ? "ArrayDel" : mode == REPLACE ? "ArraySet" : mode == APPEND ? "ArrayAdd" : "ArrayIns";

  if (!args[0].IsArray())
    env->ThrowError("%s error: array type required.", funcname);

  const auto orig_size = args[0].ArraySize();

  const int index_param_pos = mode == DEL ? 1 : 2;
  AVSValue indexes = args[index_param_pos];
  int index_count = indexes.ArraySize(); // array of parameters. a[1,2] -> [1,2]

  if (mode == INSERT || mode == REPLACE || mode == DEL) {
    if (index_count == 0)
      env->ThrowError("%s: no index specified", funcname);
  }

  const int new_size =
    mode == DEL && index_count == 1 ? orig_size - 1 :
    mode == APPEND && index_count == 0 ? orig_size + 1 :
    mode == INSERT && index_count == 1 ? orig_size + 1 :
    orig_size; // replace and recursive other cases

  if (new_size > AVSValue::ArrayMaxSize)
    env->ThrowError("%s: the array size limit (%d) is reached", funcname, AVSValue::ArrayMaxSize);

  std::vector<AVSValue> new_val(new_size);

  int action_pos;
  if (mode == APPEND)
    action_pos = orig_size; // at the end
  else {
    action_pos = indexes[0].AsInt();
    const int max_valid_pos = (mode == INSERT && index_count == 1) ? orig_size : orig_size - 1;
    if (action_pos < 0 || action_pos > max_valid_pos)
      env->ThrowError("%s: index %d out of range (array size is %d)", funcname, action_pos, orig_size);
  }

  // args is this call's own copy: the elements are moved into the new array, not copied
  AVSValue* src = args.ArrayDataMutable()[0].ArrayDataMutable();

  // before insertion/replace point
  for (int i = 0; i < action_pos; i++)
    new_val[i] = std::move(src[i]);

  if (
    ((mode == REPLACE || mode == INSERT || mode == DEL) && index_count > 1) ||
    ((mode == APPEND) && index_count >= 1))
  {
    int current_index = indexes[0].AsInt();
    if (current_index < 0 || current_index >= orig_size)
      env->ThrowError("%s: index %d out of range (array size is %d)", funcname, current_index, orig_size);
    // for multi-level array recursion is needed because there is no exact reference to an inner element
    // the inner array: APPEND has moved it to new_val already, the others not yet (action_pos == current_index)
    AVSValue& inner = mode == APPEND ? new_val[current_index] : src[current_index];
    if (mode == DEL) {
      AVSValue params[2] = { std::move(inner), index_count <= 1 ? AVSValue(nullptr, 0) : AVSValue(&indexes[1], index_count - 1) };
      new_val[current_index] = env->Invoke(funcname, AVSValue(params, 2)); // recursively
    }
    else {
      AVSValue params[3] = { std::move(inner), args[1], index_count <= 1 ? AVSValue(nullptr, 0) : AVSValue(&indexes[1], index_count - 1) };
      new_val[current_index] = env->Invoke(funcname, AVSValue(params, 3)); // recursively
    }
    mode = REPLACE;
  }
  else if (mode != DEL) {
    new_val[action_pos] = std::move(args.ArrayDataMutable()[1]); // the new element: ours as well
  }

  // after insertion/replace/delete point
  if (mode == DEL) {
    for (int i = action_pos + 1; i < orig_size; i++)
      new_val[i - 1] = std::move(src[i]);
  }
  else if (mode == REPLACE) {
    for (int i = action_pos+1; i < orig_size; i++)
      new_val[i] = std::move(src[i]);
  }
  else {
    for (int i = action_pos; i < orig_size; i++)
      new_val[i + 1] = std::move(src[i]);
  }

  if(new_size == 0)
    return AVSValue(nullptr, 0); // zero array

  return AVSValue::ArrayFromMoved(new_val.data(), new_size);
}

AVSValue ArraySetByKey(AVSValue args, void* user_data, IScriptEnvironment* env)
{
  int mode = (int)(intptr_t)user_data;
  enum ArrayMode {
    INSERT_OR_APPEND = 0,
    DEL = 1
  };
  // INSERT_OR_APPEND: 
  // signature ..s
  // parameters: [0] dictionary style array to modify; [1] value; [2] key
  // Replaces the value at the matching key, or appends a new [key, value] pair if the key is not found.

  // DEL:
  // signature .s
  // parameters: [0] dictionary style array to delete from; [1] key
  // Deletes the key-value pair if the key is found. No-op otherwise.

  const char* funcname = mode == DEL ? "ArrayDel" : "ArraySet";

  // Array of key-value pairs, e.g.
  // { {"a", element1}, { "b", element2 }, etc..}
  if (!args[0].IsArray())
    env->ThrowError("%s: array type required.", funcname);
  const int size = args[0].ArraySize();
  const char* tag = mode == DEL ? args[1].AsString() : args[2].AsString();
  int found = -1;
  // first a linear search for the key (case insensitive) to find the index of the matching pair
  for (int i = 0; i < size; i++)
  {
    AVSValue currentTagValue = args[0][i]; // two elements e.g. { "b", element2 }
    if (!currentTagValue.IsArray())
      env->ThrowError("%s: Array must contain array[string, any] elements for dictionary lookup", funcname);
    if (currentTagValue.ArraySize() < 2)
      env->ThrowError("%s: Internal array must have at least two elements (tag, value)", funcname);
    AVSValue currentTag = currentTagValue[0];
    if (currentTag.IsString() && !lstrcmpi(currentTag.AsString(), tag))
    {
      found = i;
      break;
    }
  }

  // DEL
  if (mode == DEL) {
    if (found < 0)
      return args[0]; // key not found: no-op, return the original array untouched

    const int new_size = size - 1;
    if (new_size == 0)
      return AVSValue(nullptr, 0); // delete the only element, resulting in a zero array

    std::vector<AVSValue> new_val(new_size);
    // copy before the deleted pair
    for (int i = 0; i < found; i++)
      new_val[i] = args[0][i]; // avs+: automatic deep copy
    // copy after the deleted pair
    for (int i = found + 1; i < size; i++)
      new_val[i - 1] = args[0][i];

    return AVSValue(new_val.data(), new_size); // create AVSValue from array and return
  }

  // INSERT_OR_APPEND
  // Have to copy the original array even when replacing an existing value,
  // we cannot modify the original array in place.
  const int new_size = (found >= 0) ? size : size + 1;
  if (new_size > AVSValue::ArrayMaxSize)
    env->ThrowError("%s: the array size limit (%d) is reached", funcname, AVSValue::ArrayMaxSize);
  std::vector<AVSValue> new_val(new_size);
  for (int i = 0; i < size; i++)
    new_val[i] = args[0][i]; // avs+: automatic deep copy

  AVSValue pair_elems[2] = { AVSValue(tag), args[1] };

  const int action_pos = found >= 0 ? found : size; // replace or append

  new_val[action_pos] = AVSValue(pair_elems, 2);

  return AVSValue(new_val.data(), new_size); // create AVSValue from array and return
}

// Custom comparator functions for sorting
bool customCompareBool(const std::pair<const AVSValue*, int>& a, const std::pair<const AVSValue*, int>& b) {
  return (a.first)->AsBool() < (b.first)->AsBool();
}

// v11: 64 bit content as well
bool customCompareInt(const std::pair<const AVSValue *, int>& a, const std::pair<const AVSValue *, int>& b) {
  return (a.first)->AsLong() < (b.first)->AsLong(); // v11: AsLong instead of AsInt
}

// v11: 64 bit content as well
bool customCompareFloat(const std::pair<const AVSValue*, int>& a, const std::pair<const AVSValue*, int>& b) {
  return (a.first)->AsFloat() < (b.first)->AsFloat(); // v11: AsFloat instead of AsFloatf
}

bool customCompareString(const std::pair<const AVSValue*, int>& a, const std::pair<const AVSValue*, int>& b) {
  return std::strcmp((a.first)->AsString(), (b.first)->AsString()) < 0;
}

// Shared by ArraySort and the in-place ArraySort of a variable (expression.cpp): the same order and checks.
int ArraySortOrder(const AVSValue& arr, std::vector<std::pair<const AVSValue*, int>>& order)
{
  const int size = arr.ArraySize();
  order.resize(size);
  if (size == 0)
    return ARRAYSORT_OK;

  // Create a pair of (element reference, index) with type checks
  // Note: integers and float can be mixed, sort by the broadest type
  AvsValueType finalType = arr[0].GetType();
  for (int i = 0; i < size; ++i) {
    order[i] = { &arr[i], i };
    AvsValueType currentType = order[i].first->GetType();
    if (finalType == AvsValueType::VALUE_TYPE_INT && currentType == AvsValueType::VALUE_TYPE_LONG)
    {
      // promote int to long; note: since v11: long (int64) exists
      finalType = currentType;
    }
    else if (finalType == AvsValueType::VALUE_TYPE_FLOAT && currentType == AvsValueType::VALUE_TYPE_DOUBLE)
    {
      // promote float to double; note: since v11: double exists
      finalType = currentType;
    }
    else if ((finalType == AvsValueType::VALUE_TYPE_INT || finalType == AvsValueType::VALUE_TYPE_LONG) &&
      (currentType == AvsValueType::VALUE_TYPE_FLOAT || currentType == AvsValueType::VALUE_TYPE_DOUBLE)) {
      // promote int-like to float-like; note: since v11: int64/double exists
      finalType = currentType;
    }
    // cannot mix bools, ints and strings
    if (finalType == AvsValueType::VALUE_TYPE_STRING) {
      if (currentType != AvsValueType::VALUE_TYPE_STRING)
        return ARRAYSORT_STRING_EXPECTED;
    }
    else if (finalType == AvsValueType::VALUE_TYPE_BOOL) {
      if (currentType != AvsValueType::VALUE_TYPE_BOOL)
        return ARRAYSORT_BOOL_EXPECTED;
    }
    else {
      // int-like or float-like
      if (currentType != AvsValueType::VALUE_TYPE_INT &&
        currentType != AvsValueType::VALUE_TYPE_LONG &&
        currentType != AvsValueType::VALUE_TYPE_FLOAT &&
        currentType != AvsValueType::VALUE_TYPE_DOUBLE)
        return ARRAYSORT_NUMBER_EXPECTED;
    }
  }

  switch(finalType){
  case AvsValueType::VALUE_TYPE_BOOL: std::sort(order.begin(), order.end(), customCompareBool); break;
  case AvsValueType::VALUE_TYPE_INT:
  case AvsValueType::VALUE_TYPE_LONG:
    std::sort(order.begin(), order.end(), customCompareInt); break;
  case AvsValueType::VALUE_TYPE_FLOAT:
  case AvsValueType::VALUE_TYPE_DOUBLE:
    std::sort(order.begin(), order.end(), customCompareFloat); break;
  case AvsValueType::VALUE_TYPE_STRING: std::sort(order.begin(), order.end(), customCompareString); break;
  default:
    return ARRAYSORT_UNSUPPORTED;
  }
  return ARRAYSORT_OK;
}

AVSValue ArraySort(AVSValue args, void* user_data, IScriptEnvironment* env)
{
  // [0] array to sort;

  if (!args[0].IsArray())
    env->ThrowError("ArraySort error: array type required.");

  const auto size = args[0].ArraySize();

  if (size == 0)
    return AVSValue(nullptr, 0); // zero array

  std::vector<std::pair<const AVSValue*, int>> indexedArr;
  switch (ArraySortOrder(args[0], indexedArr)) {
  case ARRAYSORT_STRING_EXPECTED: env->ThrowError("ArraySort: array contains different basic types, string expected.");
  case ARRAYSORT_BOOL_EXPECTED: env->ThrowError("ArraySort: array contains different basic types, bool expected.");
  case ARRAYSORT_NUMBER_EXPECTED: env->ThrowError("ArraySort: array contains different basic types, number expected.");
  case ARRAYSORT_UNSUPPORTED: env->ThrowError("ArraySort: unsupported data type");
  }

  // copy the results once
  std::vector<AVSValue> new_val(size);
  for (int i = 0; i < size; ++i) {
    new_val[i] = *indexedArr[i].first;
  }

  return AVSValue(new_val.data(), size);
}

AVSValue Is440(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).Is440(); }
AVSValue IsYA(AVSValue args, void*, IScriptEnvironment*)  {  return VI(args[0]).IsYA(); }
AVSValue Is410(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).Is410(); }
AVSValue Is411(AVSValue args, void*, IScriptEnvironment*) {  return VI(args[0]).Is411(); }
AVSValue IsFloat16(AVSValue args, void*, IScriptEnvironment*) { return VI(args[0]).IsFloat16(); }
AVSValue IsFloatSample(AVSValue args, void*, IScriptEnvironment*) { return VI(args[0]).IsFloatSample(); }
