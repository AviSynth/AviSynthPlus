// Avisynth C Interface Version 0.20
// Copyright 2003 Kevin Atkinson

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
// As a special exception, I give you permission to link to the
// Avisynth C interface with independent modules that communicate with
// the Avisynth C interface solely through the interfaces defined in
// avisynth_c.h, regardless of the license terms of these independent
// modules, and to copy and distribute the resulting combined work
// under terms of your choice, provided that every copy of the
// combined work is accompanied by a complete copy of the source code
// of the Avisynth C interface and Avisynth itself (with the version
// used to produce the combined work), being distributed under the
// terms of the GNU General Public License plus this exception.  An
// independent module is a module which is not derived from or based
// on Avisynth C Interface, such as 3rd-party filters, import and
// export plugins, or graphical user interfaces.

#ifndef AVS_CAPI_H
#define AVS_CAPI_H

#include "config.h"

#ifdef AVS_POSIX
// this is also defined in avs/posix.h
#ifndef AVS_HAIKU
#define __declspec(x)
#endif
#endif

#ifdef __cplusplus
#  define AVS_EXTERN_C extern "C"
#else
#  define AVS_EXTERN_C
#endif

#ifdef AVS_WINDOWS
#ifdef BUILDING_AVSCORE
#  if defined(GCC) && defined(X86_32)
#    define AVSC_CC
#  else // MSVC builds and 64-bit GCC
#    ifndef AVSC_USE_STDCALL
#      define AVSC_CC __cdecl
#    else
#      define AVSC_CC __stdcall
#    endif
#  endif
#else // needed for programs that talk to AviSynth+
#  ifndef AVSC_WIN32_GCC32 // see comment below
#    ifndef AVSC_USE_STDCALL
#      define AVSC_CC __cdecl
#    else
#      define AVSC_CC __stdcall
#    endif
#  else
#    define AVSC_CC
#  endif
#endif
#  else
#    define AVSC_CC
#endif

// Variadic API functions (avs_sprintf): __stdcall cannot take a variable argument list, compilers use
// __cdecl for them anyway (clang warns about the ignored __stdcall). AVSC_CC_VARARGS states this.
// Wherever AVSC_CC is empty, so is AVSC_CC_VARARGS. Same ABI and export name as before.
#if defined(AVS_WINDOWS) && \
    !(defined(BUILDING_AVSCORE) && defined(GCC) && defined(X86_32)) && \
    !(!defined(BUILDING_AVSCORE) && defined(AVSC_WIN32_GCC32))
#  define AVSC_CC_VARARGS __cdecl
#else
#  define AVSC_CC_VARARGS
#endif

// On 64-bit Windows, there's only one calling convention,
// so there is no difference between MSVC and GCC. On 32-bit,
// this isn't true. The convention that GCC needs to use to
// even build AviSynth+ as 32-bit makes anything that uses
// it incompatible with 32-bit MSVC builds of AviSynth+.
// The AVSC_WIN32_GCC32 define is meant to provide a user
// switchable way to make builds of FFmpeg to test 32-bit
// GCC builds of AviSynth+ without having to screw around
// with alternate headers, while still default to the usual
// situation of using 32-bit MSVC builds of AviSynth+.

// Hopefully, this situation will eventually be resolved
// and a broadly compatible solution will arise so the
// same 32-bit FFmpeg build can handle either MSVC or GCC
// builds of AviSynth+.

#define AVSC_INLINE static __inline

// Export of a plugin entry point (AvisynthPluginInit3, ...):
//   extern "C" AVS_PLUGIN_EXPORT const char* __stdcall AvisynthPluginInit3(...)
// Windows: __declspec(dllexport). POSIX: default symbol visibility, so the entry point stays
// visible when the plugin is built with -fvisibility=hidden.
// (Plain __declspec(dllexport) expands to nothing on POSIX, it still works for plugins built with default visibility.)
#ifdef AVS_WINDOWS
#  define AVS_PLUGIN_EXPORT __declspec(dllexport)
#else
#  define AVS_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

// The exception classes thrown across the core/plugin/host boundary (AvisynthError, IScriptEnvironment::NotFound).
// POSIX: their type_info must be one exported object in every library: libc++abi (macOS, Linux clang with libc++)
// matches a catch by type_info address, so a hidden copy in the core (built with -fvisibility=hidden) or in a plugin
// never matches the host's catch. libstdc++ compares the names, MSVC too. Windows: nothing needed.
#ifdef AVS_WINDOWS
#  define AVS_EXCEPTION_EXPORT
#else
#  define AVS_EXCEPTION_EXPORT __attribute__((visibility("default")))
#endif

#ifdef BUILDING_AVSCORE
#ifdef AVS_WINDOWS
#  ifndef AVS_STATIC_LIB
#    define AVSC_EXPORT __declspec(dllexport)
#  else
#    define AVSC_EXPORT
#  endif
#  define AVSC_API(ret, name) AVS_EXTERN_C AVSC_EXPORT ret AVSC_CC name
#  define AVSC_API_VARARGS(ret, name) AVS_EXTERN_C AVSC_EXPORT ret AVSC_CC_VARARGS name
#else
// POSIX: the core is built with hidden default visibility (see avs_core/CMakeLists.txt),
// only the C API and CreateScriptEnvironment/CreateScriptEnvironment2 are exported, like on Windows.
#  define AVSC_EXPORT AVS_EXTERN_C __attribute__((visibility("default")))
#  define AVSC_API(ret, name) AVS_EXTERN_C __attribute__((visibility("default"))) ret AVSC_CC name
#  define AVSC_API_VARARGS(ret, name) AVS_EXTERN_C __attribute__((visibility("default"))) ret AVSC_CC_VARARGS name
#endif
#else
#  define AVSC_EXPORT AVS_EXTERN_C AVS_PLUGIN_EXPORT // C plugin entry points: avisynth_c_plugin_init, ...
#  ifndef AVS_STATIC_LIB
#    define AVSC_IMPORT __declspec(dllimport)
#  else
#    define AVSC_IMPORT
#  endif
#  ifndef AVSC_NO_DECLSPEC
#    define AVSC_API(ret, name) AVS_EXTERN_C AVSC_IMPORT ret AVSC_CC name
#    define AVSC_API_VARARGS(ret, name) AVS_EXTERN_C AVSC_IMPORT ret AVSC_CC_VARARGS name
#  else
#    define AVSC_API(ret, name) typedef ret (AVSC_CC *name##_func)
#    define AVSC_API_VARARGS(ret, name) typedef ret (AVSC_CC_VARARGS *name##_func)
#  endif
#endif

#endif //AVS_CAPI_H
