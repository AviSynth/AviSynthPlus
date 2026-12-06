// Avisynth C Interface Version 0.20
// Copyright 2003 Kevin Atkinson

// Copyright 2020 AviSynth+ project
// Actual C Interface version follows the global Avisynth+ IF version numbers.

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
// Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
// MA 02110-1301 USA, or visit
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

// NOTE: this is a partial update of the Avisynth C interface to recognize
// new color spaces and interface elements added in Avisynth 2.60 and AviSynth+.
// This interface is not 100% Avisynth+ CPP interface equivalent.

// 170103: added new CPU constants (FMA4, AVX512xx)
// 171102: define SIZETMOD. do not use yet, experimental. Offsets are size_t instead of int. Affects x64.
// 171106: avs_get_row_size calls into avs_get_row_size_p, instead of direct field access
// 171106: avs_get_height calls into avs_get_row_size_p, instead of direct field access
// 180524: AVSC_EXPORT to dllexport in capi.h for avisynth_c_plugin_init
// 180524: avs_is_same_colorspace VideoInfo parameters to const
// 181230: Readability: functions regrouped to mix less AVSC_API and AVSC_INLINE, put together Avisynth+ specific stuff
// 181230: use #ifndef AVSC_NO_DECLSPEC for AVSC_INLINE functions which are calling API functions
// 181230: comments on avs_load_library (helper for loading API entries dynamically into a struct using AVSC_NO_DECLSPEC define)
// 181230: define alias AVS_FRAME_ALIGN as FRAME_ALIGN
// 181230: remove unused form of avs_get_rowsize and avs_get_height (kept earlier for reference)
// 190104: avs_load_library: smart fallback mechanism for Avisynth+ specific functions:
//         if they are not loadable, they will work in a classic Avisynth compatible mode
//         Example#1: e.g. avs_is_444 will call the existing avs_is_yv24 instead
//         Example#2: avs_bits_per_component will return 8 for all colorspaces (Classic Avisynth supports only 8 bits/pixel)
//         Thus the Avisynth+ specific API functions are safely callable even when connected to classic Avisynth DLL
// 2002xx  non-Windows friendly additions
// 200305  avs_vsprintf parameter type change: (void *) to va_list
// 200330: (remove test SIZETMOD define for clarity)
// 200513: user must use explicite #define AVS26_FALLBACK_SIMULATION for having fallback helpers in dynamic loaded library section
// 200513: Follow AviSynth+ V8 interface additions
//         AVS_VideoFrame struct extended with placeholder for frame property pointer
//         avs_subframe_planar_a
//         avs_copy_frame_props
//         avs_get_frame_props_ro, avs_get_frame_props_rw
//         avs_prop_num_keys, avs_prop_get_key, avs_prop_num_elements, avs_prop_get_type, avs_prop_get_data_size
//         avs_prop_get_int, avs_prop_get_float, avs_prop_get_data, avs_prop_get_clip, avs_prop_get_frame, avs_prop_get_int_array, avs_prop_get_float_array
//         avs_prop_set_int, avs_prop_set_float, avs_prop_set_data, avs_prop_set_clip, avs_prop_set_frame, avs_prop_set_int_array, avs_prop_set_float_array
//         avs_prop_delete_key, avs_clear_map
//         avs_new_video_frame_p, avs_new_video_frame_p_a
//         avs_get_env_property (internal system properties), AVS_AEP_xxx (AvsEnvProperty) enums
//         avs_get_var_try, avs_get_var_bool, avs_get_var_int, avs_get_var_double, avs_get_var_string, avs_get_var_long
//         avs_pool_allocate, avs_pool_free
// 2021:   Follow AviSynth+ V9 interface additions
//         avs_is_property_writable, avs_make_property_writable
//         Add enum AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION (AVISYNTH_INTERFACE_VERSION still exists)
//         Add enum AVS_AEP_HOST_SYSTEM_ENDIANNESS to system property request types (avs_get_env_property)
//         Add enums AVS_AEP_INTERFACE_VERSION and AVS_AEP_INTERFACE_BUGFIX for direct interface version system property request types (avs_get_env_property)
//         Bugfix 9.1: fix avs_prop_get_data
// 2023:   Follow AviSynth+ V10 interface additions
//         Add enum AVS_DEFAULT_PLANE (as 0) to plane constants 
//         prop_src argument now const in avs_new_video_frame_p and avs_new_video_frame_p_a (no change in use)
//         Add pixel_type to struct AVS_VideoFrame
//         Add avs_video_frame_get_pixel_type and avs_video_frame_amend_pixel_type for getting and setting AVS_VideoFrame pixel_type
//         Additional AviSynth+ V10 interface additions:
//         Add enum AVS_SPEAKER_xxx, AVS_IT_SPEAKER_xxx
//         Audio channel mask support API: avs_is_channel_mask_known, avs_set_channel_mask, avs_get_channel_mask

// 2025    Follow AviSynth+ V11 interface additions (AVSValue new 64-bit types); 
//         Setters are all accept AVS_Value by reference, like avs_set_to_clip did so far. (unlike avs_new_xxx inline helpers, which returns AVS_Value directly)
//         - avs_val_defined = avs_defined
//         - avs_val_is_xxx = avs_is_xxx (bool, clip, int, long_strict, string, float_strict, float, error, array)
//         - avs_set_to_xxx ~avs_new_value_xxx (bool, clip, int, long, string, float, double, error, array)
//         - avs_set_to_void = AVS_void constant direct assignment
//         - avs_get_as_xxx = avs_as_xxx   (bool, clip, int, long, string, float, error, array)
//         - avs_get_array_size = avs_array_size
//         - avs_get_array_elt = avs_array_elt
//         Including:
//         Modified INLINE typecheck and getter helpers for 64-bit data type awareness:
//         - avs_is_int, avs_is_float
//         - avs_as_int, avs_as_float
//         Strict type checkers
//         - avs_val_is_long_strict, avs_val_is_floatf_strict
//         New INLINE getter helpers for 64-bit data (prefer using API calls):
//         - avs_as_long
//         New optional plugin entry point: avisynth_c_plugin_init2
//         - A C plugin signals to AviSynth that it is V11 interface (64-bit data) ready by implementing avisynth_c_plugin_init2 as well.
//           avisynth_c_plugin_init2 has the same signature as avisynth_c_plugin_init and can
//           simply call forward to the old avisynth_c_plugin_init entry point. Both entry points can be implemented; 
//           AviSynth+ will first check avisynth_c_plugin_init2, then avisynth_c_plugin_init.
//           Don't forget to add a new 
//             avisynth_c_plugin_init2@4 = _avisynth_c_plugin_init2@4
//           line to your existing .def file on Win32.
//         Deprecated inline helper functions, which in turn would call API.
//         - avs_get_pitch => avs_get_pitch_p(p, AVS_DEFAULT_PLANE)
//           avs_get_row_size => avs_get_row_size_p(p, AVS_DEFAULT_PLANE)
//           avs_get_height => avs_get_height_p(p, AVS_DEFAULT_PLANE)
//           avs_get_read_ptr => avs_get_read_ptr_p(p, AVS_DEFAULT_PLANE)
//           avs_get_write_ptr => vs_get_write_ptr_p(p, AVS_DEFAULT_PLANE)
//           avs_release_frame => avs_release_video_frame
//           avs_copy_frame => avs_copy_video_frame
//         - Use #define AVSC_ALLOW_DEPRECATED if they still need for you, 
//           but better fix your code: use the recommended replacements.
//         Intentionally renamed AVS_VideoFrame internal fields, direct access was always prohibited, next API will remove the access.
//         Add missing AVS_MT_xxxx mode constants to header like c++ header enum MtMode
//         Add AVS_PROPDATATYPEHINT_xxx for AVSPropDataTypeHint
//         New avs_prop_get_int_saturated and avs_prop_get_float_saturated
//         New avs_prop_get_data_type_hint
//         New avs_prop_set_data_h
//         New avs_add_func_r: alternative avs_add_func which returns the result in a byref parameter
//         New AVS_ApplyFuncR type
// 20250415 V11.1 Fix AVS_Value 64 bit data member declaration for 64-bit non Intel (other than X86_X64) systems.
// 20250601 V12 Global lock acquire and release: avs_acquire_global_lock, avs_release_global_lock
// 20251127 V12 AVS_CACHE_INFORM_NUM_THREADS constant to inform the filter about the number of threads by avs_set_cache_hints
//              Add const AVS_AEP_CACHESIZE_L2 for avs_get_env_property level 2 cache size query,
// 20251202     Add avs_get_cpu_flags_ex returning full 64 bit flags, new AVX-512 group flags, ARM64 CPU flags.
// 202608xx V13 New pixel formats: YUV(A) 4:4:0, 4:1:1, 4:1:0 at all bit depths, YA (Y plus alpha)
//              AVS_CS_GENERIC_YUV440/411/410, AVS_CS_GENERIC_YA and AVS_CS_xxx constants
//              New avs_is_440, avs_is_ya, avs_is_410, avs_is_411
// 202610xx V13.1 AVS_CACHE_USER_FORWARD_BEGIN..AVS_CACHE_USER_FORWARD_END cache hint range: passed upstream through
//              the core's cache/MT guard/Prefetch/OnCPU/OnCUDA wrappers (#521)
// 20261018 V14 Bring to the level of C++ interface:
//              function type support: avs_val_is_function, avs_invoke3, avs_invoke3_try
//              New avs_val_get_type, returns AVS_VALUE_TYPE_xxx (like C++ AVSValue::GetType)
//              New avs_invoke_try, avs_invoke2, avs_invoke2_try (like C++ InvokeTry, Invoke2, Invoke2Try)
//              Add AVS_CS_RGBP8 and AVS_CS_RGBAP8 aliases (like C++ CS_RGBP8, CS_RGBAP8)
//              Add AVS_VALUE_TYPE_xxx constants for AVS_Value type (like C++ AvsValueType), plus C-only AVS_VALUE_TYPE_ERROR
//              New avs_create_map, avs_free_map: standalone property map (like C++ createMap, freeMap)
//              New avs_apply_message: write a text message onto a frame (like C++ ApplyMessage)
//              Fix avs_prop_get_xxx: NULL error pointer no longer terminates the process;
//              Fix avs_prop_get_clip: now returns a valid AVS_Clip;
//              Fix avs_prop_get_clip/frame set *error
//              Removed the Windows-only avs_load_library, AVS26_FALLBACK_SIMULATION and EXTERNAL_AVS_C_API_LOADER.
// 20261109 V14.1 Frame properties: _Range is the stored key (ITU-T H.273: 0 limited, 1 full), _ColorRange is its
//              older name with 0 and 1 swapped, an alias of the same key. No API change.
// 20261119 Fix, no API change: avs_audio_samples_from_frames and avs_frames_from_audio_samples are exact on
//              degenerate frame rates (no 64 bit overflow of the intermediate product), as the C++ API
//              VideoInfo::AudioSamplesFromFrames / FramesFromAudioSamples are in the core. These are inline
//              functions: a plugin gets the fix when it is rebuilt with this header.
// 20261203 V14.2 Scripts: a UTF-8 BOM at the start of a script (Import, Eval, also avs_invoke "Eval" text) marks
//              it as UTF-8: the BOM is skipped, and in such a script an optional [utf8]b parameter that the
//              script did not pass gets true. No API change.
// 20261206 V15 Float16 (half precision float) samples: AVS_CS_SAMPLE_BITS_F16 (sample bits code 3), AVS_CS_xxxPH,
//              AVS_CS_YH, AVS_CS_YAH constants. avs_bits_per_component is 16 and avs_component_size is 2 for them,
//              as for 16 bit integer: new avs_is_float16 (16 bit float) and avs_is_float_sample (32 or 16 bit
//              float) tell the sample type.

// Notes.
// Choose either method:
// By loading avisynth.dll/.so/.dylib dynamically, AviSynth versions with different API level can be supported.
// - Use #define AVSC_NO_DECLSPEC for function pointer definitions only: each AVSC_API(ret, name)
//   becomes a function pointer type name_func instead of a declaration.
// - Load the library dynamically and get the necessary API functions as needed.
// - Earlier AviSynth versions may contain fewer API functions.
//   By detecting the loaded AviSynth/interface version, it's the caller's responsibility
//   to call only those API functions which have valid function pointers and are documented to work.
//   E.g., you should only use frame property-related functions when the interface version is >= 9.
//   (see avs_check_version and avs_get_env_property)
// - The AVSC_INLINE helpers which call into the API are not defined with AVSC_NO_DECLSPEC.
// For linking avisynth.lib/libavisynth directly to your module:
// - Leave AVSC_NO_DECLSPEC undefined.
// - Link the provided .lib to your module.
// - Your plugin/software won't work with older AviSynth instances if it uses newer API functions.
//   The plugin DLL won't load due to dependency issues. (On Windows: platform returned code 127)
//
// API functions fixed later than they appeared.
// An entry existing in an older AviSynth DLL does not mean it works there.
// Check the interface version (and bugfix version, avs_get_env_property with
// AVS_AEP_INTERFACE_VERSION/AVS_AEP_INTERFACE_BUGFIX, V9+) before relying on these,
// or avoid the problematic use on older versions:
// - V9 (3.7.1): avs_copy_frame_props, avs_get_frame_props_ro, avs_get_frame_props_rw, avs_prop_set_frame
//   crashed in V8 (3.6.x, 3.7.0). Thus no frame property access through the C API before V9.
// - V9 (3.7.2): Win32 only: V8 functions were exported with decorated names (_avs_get_frame_props_ro@8),
//   dynamic loading by plain name failed with 3.7.1.
// - V10 (3.7.3): avs_new_video_frame_p, avs_new_video_frame_p_a crashed with a non-NULL prop_src.
// - V10: avs_prop_get_data fixed.
// - V10: C filters: an error from the child clip (fi->child->error) was not passed on (undefined behavior).
// - V14 (3.7.6): avs_prop_get_xxx with a NULL error pointer terminated the process on a failed read
//   (missing key, wrong type, index). Before V14 always pass a non-NULL error pointer.
// - V14: avs_prop_get_clip returned an invalid AVS_Clip, crash on its first use. Do not use it before V14.
// - V14: avs_prop_get_clip, avs_prop_get_frame did not set *error in V11 (3.7.4, 3.7.5), it was always 0.
//   Check the returned pointer for NULL as well.
// - V14: C filters registered as AVS_MT_NICE_FILTER: concurrent calls on the same instance shared the
//   error fields, an error could be lost or reported for another frame (#519).
// - V14: avs_add_function, avs_add_function_r on V11 (3.7.4, 3.7.5): a script call could run the callback
//   of another function of the same plugin when several were registered with the same user_data (NULL,
//   or on x64 any shared pointer). Only Windows builds made with MSVC or clang-cl (the official ones);
//   MinGW, Linux and macOS builds are not affected. Workaround: give each function its own user_data
//   pointer whose lowest byte is nonzero and differs from the others (commit 8a4edc62).
// - V14: avs_set_to_array with a NULL src and nonzero size: before V14 do not call it this way.


#ifndef __AVISYNTH_C__
#define __AVISYNTH_C__

#include "avs/config.h"
#include "avs/capi.h"
#include "avs/types.h"

#define AVS_FRAME_ALIGN FRAME_ALIGN
/////////////////////////////////////////////////////////////////////
//
// Constants
//

#ifndef __AVISYNTH_15_H__
enum {
  AVISYNTH_INTERFACE_CLASSIC_VERSION = 6,
  AVISYNTH_INTERFACE_VERSION = 15,
  AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION = 0 // reset to zero whenever the normal interface version bumps
};
#endif
// V15: the same version for the preprocessor (#if cannot test an enum), e.g. to compile code that uses
// newer API functions only with a header that declares them. Not defined before V15.
#define AVSC_HEADER_INTERFACE_VERSION 15

enum {
  AVS_SAMPLE_INT8  = 1 << 0,
  AVS_SAMPLE_INT16 = 1 << 1,
  AVS_SAMPLE_INT24 = 1 << 2,
  AVS_SAMPLE_INT32 = 1 << 3,
  AVS_SAMPLE_FLOAT = 1 << 4
};

enum {
  AVS_DEFAULT_PLANE = 0,
  AVS_PLANAR_Y = 1 << 0,
  AVS_PLANAR_U = 1 << 1,
  AVS_PLANAR_V = 1 << 2,
  AVS_PLANAR_ALIGNED = 1 << 3,
  AVS_PLANAR_Y_ALIGNED = AVS_PLANAR_Y | AVS_PLANAR_ALIGNED,
  AVS_PLANAR_U_ALIGNED = AVS_PLANAR_U | AVS_PLANAR_ALIGNED,
  AVS_PLANAR_V_ALIGNED = AVS_PLANAR_V | AVS_PLANAR_ALIGNED,
  AVS_PLANAR_A = 1 << 4,
  AVS_PLANAR_R = 1 << 5,
  AVS_PLANAR_G = 1 << 6,
  AVS_PLANAR_B = 1 << 7,
  AVS_PLANAR_A_ALIGNED = AVS_PLANAR_A | AVS_PLANAR_ALIGNED,
  AVS_PLANAR_R_ALIGNED = AVS_PLANAR_R | AVS_PLANAR_ALIGNED,
  AVS_PLANAR_G_ALIGNED = AVS_PLANAR_G | AVS_PLANAR_ALIGNED,
  AVS_PLANAR_B_ALIGNED = AVS_PLANAR_B | AVS_PLANAR_ALIGNED
};

// Colorspace properties.
enum {
  AVS_CS_YUVA = 1 << 27,
  AVS_CS_BGR = 1 << 28,
  AVS_CS_YUV = 1 << 29,
  AVS_CS_INTERLEAVED = 1 << 30,
  AVS_CS_PLANAR = 1 << 31,

  AVS_CS_SHIFT_SUB_WIDTH = 0,
  AVS_CS_SHIFT_SUB_HEIGHT = 8,
  AVS_CS_SHIFT_SAMPLE_BITS = 16,

  AVS_CS_SUB_WIDTH_MASK = 7 << AVS_CS_SHIFT_SUB_WIDTH,
  AVS_CS_SUB_WIDTH_1 = 3 << AVS_CS_SHIFT_SUB_WIDTH, // YV24
  AVS_CS_SUB_WIDTH_2 = 0 << AVS_CS_SHIFT_SUB_WIDTH, // YV12, I420, YV16
  AVS_CS_SUB_WIDTH_4 = 1 << AVS_CS_SHIFT_SUB_WIDTH, // YUV9, YV411

  AVS_CS_VPLANEFIRST = 1 << 3, // YV12, YV16, YV24, YV411, YUV9
  AVS_CS_UPLANEFIRST = 1 << 4, // I420

  AVS_CS_SUB_HEIGHT_MASK = 7 << AVS_CS_SHIFT_SUB_HEIGHT,
  AVS_CS_SUB_HEIGHT_1 = 3 << AVS_CS_SHIFT_SUB_HEIGHT, // YV16, YV24, YV411
  AVS_CS_SUB_HEIGHT_2 = 0 << AVS_CS_SHIFT_SUB_HEIGHT, // YV12, I420
  AVS_CS_SUB_HEIGHT_4 = 1 << AVS_CS_SHIFT_SUB_HEIGHT, // YUV9

  AVS_CS_SAMPLE_BITS_MASK = 7 << AVS_CS_SHIFT_SAMPLE_BITS,
  AVS_CS_SAMPLE_BITS_8 = 0 << AVS_CS_SHIFT_SAMPLE_BITS,
  AVS_CS_SAMPLE_BITS_10 = 5 << AVS_CS_SHIFT_SAMPLE_BITS,
  AVS_CS_SAMPLE_BITS_12 = 6 << AVS_CS_SHIFT_SAMPLE_BITS,
  AVS_CS_SAMPLE_BITS_14 = 7 << AVS_CS_SHIFT_SAMPLE_BITS,
  AVS_CS_SAMPLE_BITS_16 = 1 << AVS_CS_SHIFT_SAMPLE_BITS,
  AVS_CS_SAMPLE_BITS_32 = 2 << AVS_CS_SHIFT_SAMPLE_BITS,
  AVS_CS_SAMPLE_BITS_F16 = 3 << AVS_CS_SHIFT_SAMPLE_BITS, // 16 bit float (half), V15

  AVS_CS_PLANAR_MASK = AVS_CS_PLANAR | AVS_CS_INTERLEAVED | AVS_CS_YUV | AVS_CS_BGR | AVS_CS_YUVA
                       | AVS_CS_SAMPLE_BITS_MASK | AVS_CS_SUB_WIDTH_MASK | AVS_CS_SUB_HEIGHT_MASK,
  AVS_CS_PLANAR_FILTER = ~(AVS_CS_VPLANEFIRST | AVS_CS_UPLANEFIRST),

  AVS_CS_RGB_TYPE  = 1 << 0,
  AVS_CS_RGBA_TYPE = 1 << 1,

  AVS_CS_GENERIC_YUV444  = AVS_CS_PLANAR | AVS_CS_YUV  | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_1 | AVS_CS_SUB_HEIGHT_1, // 4:4:4 planar
  AVS_CS_GENERIC_YUV422  = AVS_CS_PLANAR | AVS_CS_YUV  | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_2 | AVS_CS_SUB_HEIGHT_1, // 4:2:2 planar
  AVS_CS_GENERIC_YUV420  = AVS_CS_PLANAR | AVS_CS_YUV  | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_2 | AVS_CS_SUB_HEIGHT_2, // 4:2:0 planar
  AVS_CS_GENERIC_Y       = AVS_CS_PLANAR | AVS_CS_INTERLEAVED | AVS_CS_YUV,                                             // Y only (4:0:0)
  AVS_CS_GENERIC_YA      = AVS_CS_PLANAR | AVS_CS_INTERLEAVED | AVS_CS_YUVA,                                            // Y plus alpha (4:0:0:A)
  AVS_CS_GENERIC_RGBP    = AVS_CS_PLANAR | AVS_CS_BGR  | AVS_CS_RGB_TYPE,                                               // planar RGB
  AVS_CS_GENERIC_RGBAP   = AVS_CS_PLANAR | AVS_CS_BGR  | AVS_CS_RGBA_TYPE,                                              // planar RGBA
  AVS_CS_GENERIC_YUVA444 = AVS_CS_PLANAR | AVS_CS_YUVA | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_1 | AVS_CS_SUB_HEIGHT_1, // 4:4:4:A planar
  AVS_CS_GENERIC_YUVA422 = AVS_CS_PLANAR | AVS_CS_YUVA | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_2 | AVS_CS_SUB_HEIGHT_1, // 4:2:2:A planar
  AVS_CS_GENERIC_YUVA420 = AVS_CS_PLANAR | AVS_CS_YUVA | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_2 | AVS_CS_SUB_HEIGHT_2, // 4:2:0:A planar
  AVS_CS_GENERIC_YUV440  = AVS_CS_PLANAR | AVS_CS_YUV  | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_1 | AVS_CS_SUB_HEIGHT_2, // 4:4:0 planar
  AVS_CS_GENERIC_YUVA440 = AVS_CS_PLANAR | AVS_CS_YUVA | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_1 | AVS_CS_SUB_HEIGHT_2, // 4:4:0:A planar
  AVS_CS_GENERIC_YUV411  = AVS_CS_PLANAR | AVS_CS_YUV  | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_4 | AVS_CS_SUB_HEIGHT_1, // 4:1:1 planar
  AVS_CS_GENERIC_YUVA411 = AVS_CS_PLANAR | AVS_CS_YUVA | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_4 | AVS_CS_SUB_HEIGHT_1, // 4:1:1:A planar
  AVS_CS_GENERIC_YUV410  = AVS_CS_PLANAR | AVS_CS_YUV  | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_4 | AVS_CS_SUB_HEIGHT_4, // 4:1:0 planar
  AVS_CS_GENERIC_YUVA410 = AVS_CS_PLANAR | AVS_CS_YUVA | AVS_CS_VPLANEFIRST | AVS_CS_SUB_WIDTH_4 | AVS_CS_SUB_HEIGHT_4  // 4:1:0:A planar
};

// Specific color formats
enum {
  AVS_CS_UNKNOWN = 0,
  AVS_CS_BGR24 = AVS_CS_RGB_TYPE  | AVS_CS_BGR | AVS_CS_INTERLEAVED,
  AVS_CS_BGR32 = AVS_CS_RGBA_TYPE | AVS_CS_BGR | AVS_CS_INTERLEAVED,
  AVS_CS_YUY2 = 1 << 2 | AVS_CS_YUV | AVS_CS_INTERLEAVED,
  // AVS_CS_YV12 = 1 << 3   Reserved
  // AVS_CS_I420 = 1 << 4   Reserved
  AVS_CS_RAW32 = 1 << 5 | AVS_CS_INTERLEAVED,

  AVS_CS_YV24  = AVS_CS_GENERIC_YUV444 | AVS_CS_SAMPLE_BITS_8,  // YUV 4:4:4 planar
  AVS_CS_YV16  = AVS_CS_GENERIC_YUV422 | AVS_CS_SAMPLE_BITS_8,  // YUV 4:2:2 planar
  AVS_CS_YV12  = AVS_CS_GENERIC_YUV420 | AVS_CS_SAMPLE_BITS_8,  // YUV 4:2:0 planar
  AVS_CS_I420  = AVS_CS_PLANAR | AVS_CS_YUV | AVS_CS_SAMPLE_BITS_8 | AVS_CS_UPLANEFIRST | AVS_CS_SUB_WIDTH_2 | AVS_CS_SUB_HEIGHT_2,  // YUV 4:2:0 planar
  AVS_CS_IYUV  = AVS_CS_I420,
  AVS_CS_YV411 = AVS_CS_GENERIC_YUV411 | AVS_CS_SAMPLE_BITS_8,  // YUV 4:1:1 planar
  AVS_CS_YUV9  = AVS_CS_GENERIC_YUV410 | AVS_CS_SAMPLE_BITS_8,  // YUV 4:1:0 planar
  AVS_CS_Y8    = AVS_CS_GENERIC_Y | AVS_CS_SAMPLE_BITS_8,       // Y   4:0:0 planar

  //-------------------------
  // AVS16: new planar constants go live! Experimental PF 160613
  // 10-12-14-16 bit + planar RGB + BGR48/64 160725
  AVS_CS_YUV444P10 = AVS_CS_GENERIC_YUV444 | AVS_CS_SAMPLE_BITS_10, // YUV 4:4:4 10bit samples
  AVS_CS_YUV422P10 = AVS_CS_GENERIC_YUV422 | AVS_CS_SAMPLE_BITS_10, // YUV 4:2:2 10bit samples
  AVS_CS_YUV420P10 = AVS_CS_GENERIC_YUV420 | AVS_CS_SAMPLE_BITS_10, // YUV 4:2:0 10bit samples
  AVS_CS_Y10       = AVS_CS_GENERIC_Y | AVS_CS_SAMPLE_BITS_10,      // Y   4:0:0 10bit samples

  AVS_CS_YUV444P12 = AVS_CS_GENERIC_YUV444 | AVS_CS_SAMPLE_BITS_12, // YUV 4:4:4 12bit samples
  AVS_CS_YUV422P12 = AVS_CS_GENERIC_YUV422 | AVS_CS_SAMPLE_BITS_12, // YUV 4:2:2 12bit samples
  AVS_CS_YUV420P12 = AVS_CS_GENERIC_YUV420 | AVS_CS_SAMPLE_BITS_12, // YUV 4:2:0 12bit samples
  AVS_CS_Y12       = AVS_CS_GENERIC_Y | AVS_CS_SAMPLE_BITS_12,      // Y   4:0:0 12bit samples

  AVS_CS_YUV444P14 = AVS_CS_GENERIC_YUV444 | AVS_CS_SAMPLE_BITS_14, // YUV 4:4:4 14bit samples
  AVS_CS_YUV422P14 = AVS_CS_GENERIC_YUV422 | AVS_CS_SAMPLE_BITS_14, // YUV 4:2:2 14bit samples
  AVS_CS_YUV420P14 = AVS_CS_GENERIC_YUV420 | AVS_CS_SAMPLE_BITS_14, // YUV 4:2:0 14bit samples
  AVS_CS_Y14       = AVS_CS_GENERIC_Y | AVS_CS_SAMPLE_BITS_14,      // Y   4:0:0 14bit samples

  AVS_CS_YUV444P16 = AVS_CS_GENERIC_YUV444 | AVS_CS_SAMPLE_BITS_16, // YUV 4:4:4 16bit samples
  AVS_CS_YUV422P16 = AVS_CS_GENERIC_YUV422 | AVS_CS_SAMPLE_BITS_16, // YUV 4:2:2 16bit samples
  AVS_CS_YUV420P16 = AVS_CS_GENERIC_YUV420 | AVS_CS_SAMPLE_BITS_16, // YUV 4:2:0 16bit samples
  AVS_CS_Y16       = AVS_CS_GENERIC_Y | AVS_CS_SAMPLE_BITS_16,      // Y   4:0:0 16bit samples

  // 32 bit samples (float)
  AVS_CS_YUV444PS = AVS_CS_GENERIC_YUV444 | AVS_CS_SAMPLE_BITS_32,  // YUV 4:4:4 32bit samples
  AVS_CS_YUV422PS = AVS_CS_GENERIC_YUV422 | AVS_CS_SAMPLE_BITS_32,  // YUV 4:2:2 32bit samples
  AVS_CS_YUV420PS = AVS_CS_GENERIC_YUV420 | AVS_CS_SAMPLE_BITS_32,  // YUV 4:2:0 32bit samples
  AVS_CS_Y32      = AVS_CS_GENERIC_Y | AVS_CS_SAMPLE_BITS_32,       // Y   4:0:0 32bit samples

  // RGB packed
  AVS_CS_BGR48 = AVS_CS_RGB_TYPE | AVS_CS_BGR | AVS_CS_INTERLEAVED | AVS_CS_SAMPLE_BITS_16,  // BGR 3x16 bit
  AVS_CS_BGR64 = AVS_CS_RGBA_TYPE | AVS_CS_BGR | AVS_CS_INTERLEAVED | AVS_CS_SAMPLE_BITS_16, // BGR 4x16 bit
  // no packed 32 bit (float) support for these legacy types

  // RGB planar
  AVS_CS_RGBP   = AVS_CS_GENERIC_RGBP | AVS_CS_SAMPLE_BITS_8,  // Planar RGB 8 bit samples
  AVS_CS_RGBP8  = AVS_CS_GENERIC_RGBP | AVS_CS_SAMPLE_BITS_8,  // Planar RGB 8 bit samples
  AVS_CS_RGBP10 = AVS_CS_GENERIC_RGBP | AVS_CS_SAMPLE_BITS_10, // Planar RGB 10bit samples
  AVS_CS_RGBP12 = AVS_CS_GENERIC_RGBP | AVS_CS_SAMPLE_BITS_12, // Planar RGB 12bit samples
  AVS_CS_RGBP14 = AVS_CS_GENERIC_RGBP | AVS_CS_SAMPLE_BITS_14, // Planar RGB 14bit samples
  AVS_CS_RGBP16 = AVS_CS_GENERIC_RGBP | AVS_CS_SAMPLE_BITS_16, // Planar RGB 16bit samples
  AVS_CS_RGBPS  = AVS_CS_GENERIC_RGBP | AVS_CS_SAMPLE_BITS_32, // Planar RGB 32bit samples

  // RGBA planar
  AVS_CS_RGBAP   = AVS_CS_GENERIC_RGBAP | AVS_CS_SAMPLE_BITS_8,  // Planar RGBA 8 bit samples
  AVS_CS_RGBAP8  = AVS_CS_GENERIC_RGBAP | AVS_CS_SAMPLE_BITS_8,  // Planar RGBA 8 bit samples
  AVS_CS_RGBAP10 = AVS_CS_GENERIC_RGBAP | AVS_CS_SAMPLE_BITS_10, // Planar RGBA 10bit samples
  AVS_CS_RGBAP12 = AVS_CS_GENERIC_RGBAP | AVS_CS_SAMPLE_BITS_12, // Planar RGBA 12bit samples
  AVS_CS_RGBAP14 = AVS_CS_GENERIC_RGBAP | AVS_CS_SAMPLE_BITS_14, // Planar RGBA 14bit samples
  AVS_CS_RGBAP16 = AVS_CS_GENERIC_RGBAP | AVS_CS_SAMPLE_BITS_16, // Planar RGBA 16bit samples
  AVS_CS_RGBAPS  = AVS_CS_GENERIC_RGBAP | AVS_CS_SAMPLE_BITS_32, // Planar RGBA 32bit samples

  // Planar YUVA
  AVS_CS_YUVA444    = AVS_CS_GENERIC_YUVA444 | AVS_CS_SAMPLE_BITS_8,  // YUVA 4:4:4 8bit samples
  AVS_CS_YUVA422    = AVS_CS_GENERIC_YUVA422 | AVS_CS_SAMPLE_BITS_8,  // YUVA 4:2:2 8bit samples
  AVS_CS_YUVA420    = AVS_CS_GENERIC_YUVA420 | AVS_CS_SAMPLE_BITS_8,  // YUVA 4:2:0 8bit samples

  AVS_CS_YUVA444P10 = AVS_CS_GENERIC_YUVA444 | AVS_CS_SAMPLE_BITS_10, // YUVA 4:4:4 10bit samples
  AVS_CS_YUVA422P10 = AVS_CS_GENERIC_YUVA422 | AVS_CS_SAMPLE_BITS_10, // YUVA 4:2:2 10bit samples
  AVS_CS_YUVA420P10 = AVS_CS_GENERIC_YUVA420 | AVS_CS_SAMPLE_BITS_10, // YUVA 4:2:0 10bit samples

  AVS_CS_YUVA444P12 = AVS_CS_GENERIC_YUVA444 | AVS_CS_SAMPLE_BITS_12, // YUVA 4:4:4 12bit samples
  AVS_CS_YUVA422P12 = AVS_CS_GENERIC_YUVA422 | AVS_CS_SAMPLE_BITS_12, // YUVA 4:2:2 12bit samples
  AVS_CS_YUVA420P12 = AVS_CS_GENERIC_YUVA420 | AVS_CS_SAMPLE_BITS_12, // YUVA 4:2:0 12bit samples

  AVS_CS_YUVA444P14 = AVS_CS_GENERIC_YUVA444 | AVS_CS_SAMPLE_BITS_14, // YUVA 4:4:4 14bit samples
  AVS_CS_YUVA422P14 = AVS_CS_GENERIC_YUVA422 | AVS_CS_SAMPLE_BITS_14, // YUVA 4:2:2 14bit samples
  AVS_CS_YUVA420P14 = AVS_CS_GENERIC_YUVA420 | AVS_CS_SAMPLE_BITS_14, // YUVA 4:2:0 14bit samples

  AVS_CS_YUVA444P16 = AVS_CS_GENERIC_YUVA444 | AVS_CS_SAMPLE_BITS_16, // YUVA 4:4:4 16bit samples
  AVS_CS_YUVA422P16 = AVS_CS_GENERIC_YUVA422 | AVS_CS_SAMPLE_BITS_16, // YUVA 4:2:2 16bit samples
  AVS_CS_YUVA420P16 = AVS_CS_GENERIC_YUVA420 | AVS_CS_SAMPLE_BITS_16, // YUVA 4:2:0 16bit samples

  AVS_CS_YUVA444PS  = AVS_CS_GENERIC_YUVA444 | AVS_CS_SAMPLE_BITS_32, // YUVA 4:4:4 32bit samples
  AVS_CS_YUVA422PS  = AVS_CS_GENERIC_YUVA422 | AVS_CS_SAMPLE_BITS_32, // YUVA 4:2:2 32bit samples
  AVS_CS_YUVA420PS  = AVS_CS_GENERIC_YUVA420 | AVS_CS_SAMPLE_BITS_32, // YUVA 4:2:0 32bit samples

  // Planar YUV(A) 4:4:0 - 2026-07-29
  AVS_CS_YUV440     = AVS_CS_GENERIC_YUV440 | AVS_CS_SAMPLE_BITS_8,   // YUV 4:4:0 8bit samples
  AVS_CS_YUV440P10  = AVS_CS_GENERIC_YUV440 | AVS_CS_SAMPLE_BITS_10,  // YUV 4:4:0 10bit samples
  AVS_CS_YUV440P12  = AVS_CS_GENERIC_YUV440 | AVS_CS_SAMPLE_BITS_12,  // YUV 4:4:0 12bit samples
  AVS_CS_YUV440P14  = AVS_CS_GENERIC_YUV440 | AVS_CS_SAMPLE_BITS_14,  // YUV 4:4:0 14bit samples
  AVS_CS_YUV440P16  = AVS_CS_GENERIC_YUV440 | AVS_CS_SAMPLE_BITS_16,  // YUV 4:4:0 16bit samples
  AVS_CS_YUV440PS   = AVS_CS_GENERIC_YUV440 | AVS_CS_SAMPLE_BITS_32,  // YUV 4:4:0 32bit samples

  AVS_CS_YUVA440    = AVS_CS_GENERIC_YUVA440 | AVS_CS_SAMPLE_BITS_8,  // YUVA 4:4:0 8bit samples
  AVS_CS_YUVA440P10 = AVS_CS_GENERIC_YUVA440 | AVS_CS_SAMPLE_BITS_10, // YUVA 4:4:0 10bit samples
  AVS_CS_YUVA440P12 = AVS_CS_GENERIC_YUVA440 | AVS_CS_SAMPLE_BITS_12, // YUVA 4:4:0 12bit samples
  AVS_CS_YUVA440P14 = AVS_CS_GENERIC_YUVA440 | AVS_CS_SAMPLE_BITS_14, // YUVA 4:4:0 14bit samples
  AVS_CS_YUVA440P16 = AVS_CS_GENERIC_YUVA440 | AVS_CS_SAMPLE_BITS_16, // YUVA 4:4:0 16bit samples
  AVS_CS_YUVA440PS  = AVS_CS_GENERIC_YUVA440 | AVS_CS_SAMPLE_BITS_32, // YUVA 4:4:0 32bit samples

  // Planar YUV(A) 4:1:1 additional formats - 2026-08-25
  AVS_CS_YUV411     = AVS_CS_YV411,                                   // YUV 4:1:1 10bit samples
  AVS_CS_YUV411P10  = AVS_CS_GENERIC_YUV411 | AVS_CS_SAMPLE_BITS_10,  // YUV 4:1:1 10bit samples
  AVS_CS_YUV411P12  = AVS_CS_GENERIC_YUV411 | AVS_CS_SAMPLE_BITS_12,  // YUV 4:1:1 12bit samples
  AVS_CS_YUV411P14  = AVS_CS_GENERIC_YUV411 | AVS_CS_SAMPLE_BITS_14,  // YUV 4:1:1 14bit samples
  AVS_CS_YUV411P16  = AVS_CS_GENERIC_YUV411 | AVS_CS_SAMPLE_BITS_16,  // YUV 4:1:1 16bit samples
  AVS_CS_YUV411PS   = AVS_CS_GENERIC_YUV411 | AVS_CS_SAMPLE_BITS_32,  // YUV 4:1:1 32bit samples

  AVS_CS_YUVA411    = AVS_CS_GENERIC_YUVA411 | AVS_CS_SAMPLE_BITS_8,  // YUVA 4:1:1 8bit samples
  AVS_CS_YUVA411P10 = AVS_CS_GENERIC_YUVA411 | AVS_CS_SAMPLE_BITS_10, // YUVA 4:1:1 10bit samples
  AVS_CS_YUVA411P12 = AVS_CS_GENERIC_YUVA411 | AVS_CS_SAMPLE_BITS_12, // YUVA 4:1:1 12bit samples
  AVS_CS_YUVA411P14 = AVS_CS_GENERIC_YUVA411 | AVS_CS_SAMPLE_BITS_14, // YUVA 4:1:1 14bit samples
  AVS_CS_YUVA411P16 = AVS_CS_GENERIC_YUVA411 | AVS_CS_SAMPLE_BITS_16, // YUVA 4:1:1 16bit samples
  AVS_CS_YUVA411PS  = AVS_CS_GENERIC_YUVA411 | AVS_CS_SAMPLE_BITS_32, // YUVA 4:1:1 32bit samples

  // Planar YUV(A) 4:1:0 - 2026-08-25
  AVS_CS_YUV410     = AVS_CS_YUV9,                                    // YUV 4:1:0 8bit samples
  AVS_CS_YUV410P10  = AVS_CS_GENERIC_YUV410 | AVS_CS_SAMPLE_BITS_10,  // YUV 4:1:0 10bit samples
  AVS_CS_YUV410P12  = AVS_CS_GENERIC_YUV410 | AVS_CS_SAMPLE_BITS_12,  // YUV 4:1:0 12bit samples
  AVS_CS_YUV410P14  = AVS_CS_GENERIC_YUV410 | AVS_CS_SAMPLE_BITS_14,  // YUV 4:1:0 14bit samples
  AVS_CS_YUV410P16  = AVS_CS_GENERIC_YUV410 | AVS_CS_SAMPLE_BITS_16,  // YUV 4:1:0 16bit samples
  AVS_CS_YUV410PS   = AVS_CS_GENERIC_YUV410 | AVS_CS_SAMPLE_BITS_32,  // YUV 4:1:0 32bit samples

  AVS_CS_YUVA410    = AVS_CS_GENERIC_YUVA410 | AVS_CS_SAMPLE_BITS_8,  // YUVA 4:1:0 8bit samples
  AVS_CS_YUVA410P10 = AVS_CS_GENERIC_YUVA410 | AVS_CS_SAMPLE_BITS_10, // YUVA 4:1:0 10bit samples
  AVS_CS_YUVA410P12 = AVS_CS_GENERIC_YUVA410 | AVS_CS_SAMPLE_BITS_12, // YUVA 4:1:0 12bit samples
  AVS_CS_YUVA410P14 = AVS_CS_GENERIC_YUVA410 | AVS_CS_SAMPLE_BITS_14, // YUVA 4:1:0 14bit samples
  AVS_CS_YUVA410P16 = AVS_CS_GENERIC_YUVA410 | AVS_CS_SAMPLE_BITS_16, // YUVA 4:1:0 16bit samples
  AVS_CS_YUVA410PS  = AVS_CS_GENERIC_YUVA410 | AVS_CS_SAMPLE_BITS_32, // YUVA 4:1:0 32bit samples

  // Y plus alpha 4:0:0 - 2026-08-25
  AVS_CS_YA8  = AVS_CS_GENERIC_YA | AVS_CS_SAMPLE_BITS_8,  // Y plus alpha 4:0:0 planar 8bit samples
  AVS_CS_YA10 = AVS_CS_GENERIC_YA | AVS_CS_SAMPLE_BITS_10, // Y plus alpha 4:0:0 planar 10bit samples
  AVS_CS_YA12 = AVS_CS_GENERIC_YA | AVS_CS_SAMPLE_BITS_12, // Y plus alpha 4:0:0 planar 12bit samples
  AVS_CS_YA14 = AVS_CS_GENERIC_YA | AVS_CS_SAMPLE_BITS_14, // Y plus alpha 4:0:0 planar 14bit samples
  AVS_CS_YA16 = AVS_CS_GENERIC_YA | AVS_CS_SAMPLE_BITS_16, // Y plus alpha 4:0:0 planar 16bit samples
  AVS_CS_YAS  = AVS_CS_GENERIC_YA | AVS_CS_SAMPLE_BITS_32, // Y plus alpha 4:0:0 planar 32bit samples, float

  AVS_CS_YS  = AVS_CS_Y32, // Y   4:0:0 32bit samples, float alias

  // 16 bit float (half) samples, V15. avs_bits_per_component 16, avs_component_size 2: check avs_is_float16
  AVS_CS_YUV444PH  = AVS_CS_GENERIC_YUV444  | AVS_CS_SAMPLE_BITS_F16, // YUV 4:4:4 16bit float samples
  AVS_CS_YUV422PH  = AVS_CS_GENERIC_YUV422  | AVS_CS_SAMPLE_BITS_F16, // YUV 4:2:2 16bit float samples
  AVS_CS_YUV420PH  = AVS_CS_GENERIC_YUV420  | AVS_CS_SAMPLE_BITS_F16, // YUV 4:2:0 16bit float samples
  AVS_CS_YUV440PH  = AVS_CS_GENERIC_YUV440  | AVS_CS_SAMPLE_BITS_F16, // YUV 4:4:0 16bit float samples
  AVS_CS_YUV411PH  = AVS_CS_GENERIC_YUV411  | AVS_CS_SAMPLE_BITS_F16, // YUV 4:1:1 16bit float samples
  AVS_CS_YUV410PH  = AVS_CS_GENERIC_YUV410  | AVS_CS_SAMPLE_BITS_F16, // YUV 4:1:0 16bit float samples
  AVS_CS_YH        = AVS_CS_GENERIC_Y       | AVS_CS_SAMPLE_BITS_F16, // Y   4:0:0 16bit float samples
  AVS_CS_RGBPH     = AVS_CS_GENERIC_RGBP    | AVS_CS_SAMPLE_BITS_F16, // Planar RGB 16bit float samples
  AVS_CS_RGBAPH    = AVS_CS_GENERIC_RGBAP   | AVS_CS_SAMPLE_BITS_F16, // Planar RGBA 16bit float samples
  AVS_CS_YUVA444PH = AVS_CS_GENERIC_YUVA444 | AVS_CS_SAMPLE_BITS_F16, // YUVA 4:4:4 16bit float samples
  AVS_CS_YUVA422PH = AVS_CS_GENERIC_YUVA422 | AVS_CS_SAMPLE_BITS_F16, // YUVA 4:2:2 16bit float samples
  AVS_CS_YUVA420PH = AVS_CS_GENERIC_YUVA420 | AVS_CS_SAMPLE_BITS_F16, // YUVA 4:2:0 16bit float samples
  AVS_CS_YUVA440PH = AVS_CS_GENERIC_YUVA440 | AVS_CS_SAMPLE_BITS_F16, // YUVA 4:4:0 16bit float samples
  AVS_CS_YUVA411PH = AVS_CS_GENERIC_YUVA411 | AVS_CS_SAMPLE_BITS_F16, // YUVA 4:1:1 16bit float samples
  AVS_CS_YUVA410PH = AVS_CS_GENERIC_YUVA410 | AVS_CS_SAMPLE_BITS_F16, // YUVA 4:1:0 16bit float samples
  AVS_CS_YAH       = AVS_CS_GENERIC_YA      | AVS_CS_SAMPLE_BITS_F16  // Y plus alpha 4:0:0 16bit float samples
};

// AvsChannelMask enum: Unshifted channel mask constants like in WAVEFORMATEXTENSIBLE
// in AvsImageTypeFlags they are shifted by 4 bits
enum {
  AVS_MASK_SPEAKER_FRONT_LEFT = 0x1,
  AVS_MASK_SPEAKER_FRONT_RIGHT = 0x2,
  AVS_MASK_SPEAKER_FRONT_CENTER = 0x4,
  AVS_MASK_SPEAKER_LOW_FREQUENCY = 0x8,
  AVS_MASK_SPEAKER_BACK_LEFT = 0x10,
  AVS_MASK_SPEAKER_BACK_RIGHT = 0x20,
  AVS_MASK_SPEAKER_FRONT_LEFT_OF_CENTER = 0x40,
  AVS_MASK_SPEAKER_FRONT_RIGHT_OF_CENTER = 0x80,
  AVS_MASK_SPEAKER_BACK_CENTER = 0x100,
  AVS_MASK_SPEAKER_SIDE_LEFT = 0x200,
  AVS_MASK_SPEAKER_SIDE_RIGHT = 0x400,
  AVS_MASK_SPEAKER_TOP_CENTER = 0x800,
  AVS_MASK_SPEAKER_TOP_FRONT_LEFT = 0x1000,
  AVS_MASK_SPEAKER_TOP_FRONT_CENTER = 0x2000,
  AVS_MASK_SPEAKER_TOP_FRONT_RIGHT = 0x4000,
  AVS_MASK_SPEAKER_TOP_BACK_LEFT = 0x8000,
  AVS_MASK_SPEAKER_TOP_BACK_CENTER = 0x10000,
  AVS_MASK_SPEAKER_TOP_BACK_RIGHT = 0x20000,
  // Bit mask locations used up for the above positions
  AVS_MASK_SPEAKER_DEFINED = 0x0003FFFF,
  // Bit mask locations reserved for future use
  AVS_MASK_SPEAKER_RESERVED = 0x7FFC0000,
  // Used to specify that any possible permutation of speaker configurations
  // Due to lack of available bits this one is put differently into image_type
  AVS_MASK_SPEAKER_ALL = 0x80000000
};

// AvsImageTypeFlags
enum {
  AVS_IT_BFF = 1 << 0,
  AVS_IT_TFF = 1 << 1,
  AVS_IT_FIELDBASED = 1 << 2,

  // Audio channel mask support
  AVS_IT_HAS_CHANNELMASK = 1 << 3,
  // shifted by 4 bits compared to WAVEFORMATEXTENSIBLE dwChannelMask
  // otherwise same as AvsChannelMask
  AVS_IT_SPEAKER_FRONT_LEFT = 0x1 << 4,
  AVS_IT_SPEAKER_FRONT_RIGHT = 0x2 << 4,
  AVS_IT_SPEAKER_FRONT_CENTER = 0x4 << 4,
  AVS_IT_SPEAKER_LOW_FREQUENCY = 0x8 << 4,
  AVS_IT_SPEAKER_BACK_LEFT = 0x10 << 4,
  AVS_IT_SPEAKER_BACK_RIGHT = 0x20 << 4,
  AVS_IT_SPEAKER_FRONT_LEFT_OF_CENTER = 0x40 << 4,
  AVS_IT_SPEAKER_FRONT_RIGHT_OF_CENTER = 0x80 << 4,
  AVS_IT_SPEAKER_BACK_CENTER = 0x100 << 4,
  AVS_IT_SPEAKER_SIDE_LEFT = 0x200 << 4,
  AVS_IT_SPEAKER_SIDE_RIGHT = 0x400 << 4,
  AVS_IT_SPEAKER_TOP_CENTER = 0x800 << 4,
  AVS_IT_SPEAKER_TOP_FRONT_LEFT = 0x1000 << 4,
  AVS_IT_SPEAKER_TOP_FRONT_CENTER = 0x2000 << 4,
  AVS_IT_SPEAKER_TOP_FRONT_RIGHT = 0x4000 << 4,
  AVS_IT_SPEAKER_TOP_BACK_LEFT = 0x8000 << 4,
  AVS_IT_SPEAKER_TOP_BACK_CENTER = 0x10000 << 4,
  AVS_IT_SPEAKER_TOP_BACK_RIGHT = 0x20000 << 4,
  // End of officially defined speaker bits
  // The next one is special, since cannot shift SPEAKER_ALL 0x80000000 further.
  // Set mask and get mask handles it.
  AVS_IT_SPEAKER_ALL = 0x40000 << 4,
  // Mask for the defined 18 bits + SPEAKER_ALL
  AVS_IT_SPEAKER_BITS_MASK = (AVS_MASK_SPEAKER_DEFINED << 4) | AVS_IT_SPEAKER_ALL,
  AVS_IT_NEXT_AVAILABLE = 1 << 23
};

enum {
  AVS_FILTER_TYPE = 1,
  AVS_FILTER_INPUT_COLORSPACE = 2,
  AVS_FILTER_OUTPUT_TYPE = 9,
  AVS_FILTER_NAME = 4,
  AVS_FILTER_AUTHOR = 5,
  AVS_FILTER_VERSION = 6,
  AVS_FILTER_ARGS = 7,
  AVS_FILTER_ARGS_INFO = 8,
  AVS_FILTER_ARGS_DESCRIPTION = 10,
  AVS_FILTER_DESCRIPTION = 11
};

enum {  // SUBTYPES
  AVS_FILTER_TYPE_AUDIO = 1,
  AVS_FILTER_TYPE_VIDEO = 2,
  AVS_FILTER_OUTPUT_TYPE_SAME = 3,
  AVS_FILTER_OUTPUT_TYPE_DIFFERENT = 4
};

enum {
  AVS_CACHE_25_NOTHING_26_UNUSED = 0,
  // New 2.6 explicitly defined cache hints.
  AVS_CACHE_NOTHING = 10, // Do not cache video.
  AVS_CACHE_WINDOW = 11, // Hard protect up to X frames within a range of X from the current frame N.
  AVS_CACHE_GENERIC = 12, // LRU cache up to X frames.
  AVS_CACHE_FORCE_GENERIC = 13, // LRU cache up to X frames, override any previous CACHE_WINDOW.

  AVS_CACHE_GET_POLICY = 30, // Get the current policy.
  AVS_CACHE_GET_WINDOW = 31, // Get the current window h_span.
  AVS_CACHE_GET_RANGE = 32, // Get the current generic frame range.

  // Set Audio cache mode and answers to CACHE_GETCHILD_AUDIO_MODE
  AVS_CACHE_AUDIO = 50, // Explicitly do cache audio, X byte cache.
  AVS_CACHE_AUDIO_NOTHING = 51, // Explicitly do not cache audio.
  AVS_CACHE_AUDIO_NONE = 52, // Audio cache off (auto mode), X byte initial cache.
  AVS_CACHE_AUDIO_AUTO_START_OFF = 52, // synonym
  AVS_CACHE_AUDIO_AUTO = 53, // Audio cache on (auto mode), X byte initial cache.
  AVS_CACHE_AUDIO_AUTO_START_ON = 53, // synonym

  // These just returns actual value if clip is cached
  AVS_CACHE_GET_AUDIO_POLICY = 70, // Get the current audio policy.
  AVS_CACHE_GET_AUDIO_SIZE = 71, // Get the current audio cache size.

  AVS_CACHE_PREFETCH_FRAME = 100, // n/a Queue request to prefetch frame N.
  AVS_CACHE_PREFETCH_GO = 101, // n/a Action video prefetches.

  AVS_CACHE_PREFETCH_AUDIO_BEGIN = 120, // n/a Begin queue request transaction to prefetch audio (take critical section).
  AVS_CACHE_PREFETCH_AUDIO_STARTLO = 121, // n/a Set low 32 bits of start.
  AVS_CACHE_PREFETCH_AUDIO_STARTHI = 122, // n/a Set high 32 bits of start.
  AVS_CACHE_PREFETCH_AUDIO_COUNT = 123, // n/a Set low 32 bits of length.
  AVS_CACHE_PREFETCH_AUDIO_COMMIT = 124, // n/a Enqueue request transaction to prefetch audio (release critical section).
  AVS_CACHE_PREFETCH_AUDIO_GO = 125, // n/a Action audio prefetches.

  AVS_CACHE_GETCHILD_CACHE_MODE = 200, // n/a Cache ask Child for desired video cache mode.
  AVS_CACHE_GETCHILD_CACHE_SIZE = 201, // n/a Cache ask Child for desired video cache size.

  // Filters are queried about their desired audio cache mode.
  // Child can answer them with CACHE_AUDIO_xxx
  AVS_CACHE_GETCHILD_AUDIO_MODE = 202, // Cache ask Child for desired audio cache mode.
  AVS_CACHE_GETCHILD_AUDIO_SIZE = 203, // Cache ask Child for desired audio cache size.

  AVS_CACHE_GETCHILD_COST = 220, // n/a Cache ask Child for estimated processing cost.
  AVS_CACHE_COST_ZERO = 221, // n/a Child response of zero cost (ptr arithmetic only).
  AVS_CACHE_COST_UNIT = 222, // n/a Child response of unit cost (less than or equal 1 full frame blit).
  AVS_CACHE_COST_LOW = 223, // n/a Child response of light cost. (Fast)
  AVS_CACHE_COST_MED = 224, // n/a Child response of medium cost. (Real time)
  AVS_CACHE_COST_HI = 225, // n/a Child response of heavy cost. (Slow)

  AVS_CACHE_GETCHILD_THREAD_MODE = 240, // n/a Cache ask Child for thread safety.
  AVS_CACHE_THREAD_UNSAFE = 241, // n/a Only 1 thread allowed for all instances. 2.5 filters default!
  AVS_CACHE_THREAD_CLASS = 242, // n/a Only 1 thread allowed for each instance. 2.6 filters default!
  AVS_CACHE_THREAD_SAFE = 243, // n/a Allow all threads in any instance.
  AVS_CACHE_THREAD_OWN = 244, // n/a Safe but limit to 1 thread, internally threaded.

  AVS_CACHE_GETCHILD_ACCESS_COST = 260, // Cache ask Child for preferred access pattern.
  AVS_CACHE_ACCESS_RAND = 261, // Filter is access order agnostic.
  AVS_CACHE_ACCESS_SEQ0 = 262, // Filter prefers sequential access (low cost)
  AVS_CACHE_ACCESS_SEQ1 = 263, // Filter needs sequential access (high cost)

  AVS_CACHE_AVSPLUS_CONSTANTS = 500,    // Smaller values are reserved for classic Avisynth

  AVS_CACHE_DONT_CACHE_ME = 501,              // Filters that don't need caching (eg. trim, cache etc.) should return 1 to this request
  AVS_CACHE_SET_MIN_CAPACITY = 502,
  AVS_CACHE_SET_MAX_CAPACITY = 503,
  AVS_CACHE_GET_MIN_CAPACITY = 504,
  AVS_CACHE_GET_MAX_CAPACITY = 505,
  AVS_CACHE_GET_SIZE = 506,
  AVS_CACHE_GET_REQUESTED_CAP = 507,
  AVS_CACHE_GET_CAPACITY = 508,
  AVS_CACHE_GET_MTMODE = 509,                 // Filters specify their desired MT mode, see enum MtMode

  // By returning IS_CACHE_ANS to IS_CACHE_REQ, we tell the caller we are a cache
  AVS_CACHE_IS_CACHE_REQ = 510,
  AVS_CACHE_IS_CACHE_ANS = 511,
  // By returning IS_MTGUARD_ANS to IS_MTGUARD_REQ, we tell the caller we are an mt guard
  AVS_CACHE_IS_MTGUARD_REQ = 512,
  AVS_CACHE_IS_MTGUARD_ANS = 513,

  // v12
  AVS_CACHE_INFORM_NUM_THREADS = 514, // Allows a filter to receive the number of prefetch threads via set_cache_hints


  AVS_CACHE_AVSPLUS_CUDA_CONSTANTS = 600,

  AVS_CACHE_GET_DEV_TYPE = 601,          // Device types a filter can return
  AVS_CACHE_GET_CHILD_DEV_TYPE = 602,    // Device types a fitler can receive

  AVS_CACHE_USER_CONSTANTS = 1000,      // Smaller values are reserved for the core

  // V13.1 (AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION 1)
  // User defined hints in this range are passed upstream through the core's internal
  // wrappers (cache, MT guard, Prefetch, OnCPU/OnCUDA), returning the result of the
  // filter.
  AVS_CACHE_USER_FORWARD_BEGIN = 0x40000000,
  AVS_CACHE_USER_FORWARD_END = 0x7FFFFFFF // inclusive
};



// enums for frame property functions
// AVSPropTypes
enum {
  AVS_PROPTYPE_UNSET = 'u',
  AVS_PROPTYPE_INT = 'i',
  AVS_PROPTYPE_FLOAT = 'f',
  AVS_PROPTYPE_DATA = 's',
  AVS_PROPTYPE_CLIP = 'c',
  AVS_PROPTYPE_FRAME = 'v'
};

// AVSGetPropErrors for avs_prop_get_...
enum {
  AVS_GETPROPERROR_SUCCESS = 0,
  AVS_GETPROPERROR_UNSET = 1,
  AVS_GETPROPERROR_TYPE = 2,
  AVS_GETPROPERROR_ERROR = 3,
  AVS_GETPROPERROR_INDEX = 4
};

// AVSPropAppendMode for avs_prop_set_...
enum {
  AVS_PROPAPPENDMODE_REPLACE = 0,
  AVS_PROPAPPENDMODE_APPEND = 1,
  AVS_PROPAPPENDMODE_TOUCH = 2 // n/a
};

// AVSPropDataTypeHint, used with prop_set_data_h
enum {
  AVS_PROPDATATYPEHINT_UNKNOWN = -1, // dtUnknown = -1,
  AVS_PROPDATATYPEHINT_BINARY = 0, // dtBinary = 0,
  AVS_PROPDATATYPEHINT_UTF8 = 1 // dtUtf8 = 1
};


// AvsEnvProperty for avs_get_env_property
enum {
  AVS_AEP_PHYSICAL_CPUS = 1,
  AVS_AEP_LOGICAL_CPUS = 2,
  AVS_AEP_THREADPOOL_THREADS = 3,
  AVS_AEP_FILTERCHAIN_THREADS = 4,
  AVS_AEP_THREAD_ID = 5,
  AVS_AEP_VERSION = 6,
  AVS_AEP_HOST_SYSTEM_ENDIANNESS = 7,
  AVS_AEP_INTERFACE_VERSION = 8,
  AVS_AEP_INTERFACE_BUGFIX = 9,
  AVS_AEP_CACHESIZE_L2 = 10, // v12

  // Neo additionals
  AVS_AEP_NUM_DEVICES = 901,
  AVS_AEP_FRAME_ALIGN = 902,
  AVS_AEP_PLANE_ALIGN = 903,

  AVS_AEP_SUPPRESS_THREAD = 921,
  AVS_AEP_GETFRAME_RECURSIVE = 922
};

// enum AvsAllocType for avs_allocate
enum {
  AVS_ALLOCTYPE_NORMAL_ALLOC = 1,
  AVS_ALLOCTYPE_POOLED_ALLOC = 2
};

// Multithreading behaviour. AVS_Clip avs_set_cache_hints can return them on AVS_CACHE_GET_MTMODE query
// AVS_MT_NICE_FILTER C filters: reliable error reporting from V14 only (#519), before V14 an error
// set in a concurrent call could be lost or reported for another frame.
enum {
  AVS_MT_INVALID = 0,
  AVS_MT_NICE_FILTER = 1,
  AVS_MT_MULTI_INSTANCE = 2,
  AVS_MT_SERIALIZED = 3,
  AVS_MT_SPECIAL_MT = 4,
  AVS_MT_MODE_COUNT = 5
};


#ifdef BUILDING_AVSCORE
AVSValue create_c_video_filter(AVSValue args, void * user_data, IScriptEnvironment * e0);

struct AVS_ScriptEnvironment {
        IScriptEnvironment * env;
        const char * error;
        AVS_ScriptEnvironment(IScriptEnvironment * e = 0)
                : env(e), error(0) {}
};
#endif

typedef struct AVS_Clip AVS_Clip;
typedef struct AVS_ScriptEnvironment AVS_ScriptEnvironment;

/////////////////////////////////////////////////////////////////////
//
// AVS_VideoInfo
//

// AVS_VideoInfo is laid out identically to VideoInfo
typedef struct AVS_VideoInfo {
  int width, height;    // width=0 means no video
  unsigned fps_numerator, fps_denominator;
  int num_frames;

  int pixel_type;

  int audio_samples_per_second;   // 0 means no audio
  int sample_type;
  int64_t num_audio_samples;
  int nchannels;

  // Image type properties
  // BFF, TFF, FIELDBASED. Also used for storing Channel Mask
  // Manipulate it through the channelmask interface calls 
  int image_type;
} AVS_VideoInfo;

// useful functions of the above
AVSC_INLINE int avs_has_video(const AVS_VideoInfo * p)
        { return (p->width!=0); }

AVSC_INLINE int avs_has_audio(const AVS_VideoInfo * p)
        { return (p->audio_samples_per_second!=0); }

AVSC_INLINE int avs_is_rgb(const AVS_VideoInfo * p)
        { return !!(p->pixel_type&AVS_CS_BGR); }

AVSC_INLINE int avs_is_rgb24(const AVS_VideoInfo * p)
        { return ((p->pixel_type&AVS_CS_BGR24)==AVS_CS_BGR24) && ((p->pixel_type & AVS_CS_SAMPLE_BITS_MASK) == AVS_CS_SAMPLE_BITS_8); }

AVSC_INLINE int avs_is_rgb32(const AVS_VideoInfo * p)
       { return ((p->pixel_type&AVS_CS_BGR32)==AVS_CS_BGR32) && ((p->pixel_type & AVS_CS_SAMPLE_BITS_MASK) == AVS_CS_SAMPLE_BITS_8); }

AVSC_INLINE int avs_is_yuv(const AVS_VideoInfo * p)
        { return !!(p->pixel_type&AVS_CS_YUV ); }

AVSC_INLINE int avs_is_yuy2(const AVS_VideoInfo * p)
        { return (p->pixel_type & AVS_CS_YUY2) == AVS_CS_YUY2; }

AVSC_API(int, avs_is_yv24)(const AVS_VideoInfo * p); // avs+: for generic 444 check, use avs_is_yuv444

AVSC_API(int, avs_is_yv16)(const AVS_VideoInfo * p); // avs+: for generic 422 check, use avs_is_yuv422

AVSC_API(int, avs_is_yv12)(const AVS_VideoInfo * p) ; // avs+: for generic 420 check, use avs_is_yuv420

AVSC_API(int, avs_is_yv411)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_y8)(const AVS_VideoInfo * p); // avs+: for generic grayscale, use avs_is_y

AVSC_API(int, avs_get_plane_width_subsampling)(const AVS_VideoInfo * p, int plane);

AVSC_API(int, avs_get_plane_height_subsampling)(const AVS_VideoInfo * p, int plane);

AVSC_API(int, avs_bits_per_pixel)(const AVS_VideoInfo * p);

AVSC_API(int, avs_bytes_from_pixels)(const AVS_VideoInfo * p, int pixels);

AVSC_API(int, avs_row_size)(const AVS_VideoInfo * p, int plane);

AVSC_API(int, avs_bmp_size)(const AVS_VideoInfo * vi);

AVSC_API(int, avs_is_color_space)(const AVS_VideoInfo * p, int c_space);

// no API for these, inline helper functions

// this is _not_ for frame properties
AVSC_INLINE int avs_is_property(const AVS_VideoInfo * p, int property)
{
  return ((p->image_type & property) == property);
}

AVSC_INLINE int avs_is_planar(const AVS_VideoInfo * p)
{
  return !!(p->pixel_type & AVS_CS_PLANAR);
}

AVSC_INLINE int avs_is_field_based(const AVS_VideoInfo * p)
{
  return !!(p->image_type & AVS_IT_FIELDBASED);
}

AVSC_INLINE int avs_is_parity_known(const AVS_VideoInfo * p)
{
  return ((p->image_type & AVS_IT_FIELDBASED) && (p->image_type & (AVS_IT_BFF | AVS_IT_TFF)));
}

AVSC_INLINE int avs_is_bff(const AVS_VideoInfo * p)
{
  return !!(p->image_type & AVS_IT_BFF);
}

AVSC_INLINE int avs_is_tff(const AVS_VideoInfo * p)
{
  return !!(p->image_type & AVS_IT_TFF);
}

AVSC_INLINE int avs_samples_per_second(const AVS_VideoInfo * p)
        { return p->audio_samples_per_second; }

AVSC_INLINE int avs_bytes_per_channel_sample(const AVS_VideoInfo * p)
{
    switch (p->sample_type) {
      case AVS_SAMPLE_INT8:  return sizeof(signed char);
      case AVS_SAMPLE_INT16: return sizeof(signed short);
      case AVS_SAMPLE_INT24: return 3;
      case AVS_SAMPLE_INT32: return sizeof(signed int);
      case AVS_SAMPLE_FLOAT: return sizeof(float);
      default: return 0;
    }
}

AVSC_INLINE int avs_bytes_per_audio_sample(const AVS_VideoInfo * p)
        { return p->nchannels*avs_bytes_per_channel_sample(p);}

/* Exact frame <-> audio sample conversion, the same results as VideoInfo::AudioSamplesFromFrames and
   VideoInfo::FramesFromAudioSamples in the core (avs_core/core/interface.cpp).
   Every product is split so that no step overflows 64 bits; the result saturates
   to the range of the return type. Frame rate fields are 32 bit unsigned, the sample rate is an int. */
AVSC_INLINE void avsc_umul64_wide(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo)
{
  const uint64_t a_lo = a & 0xFFFFFFFFull, a_hi = a >> 32;
  const uint64_t b_lo = b & 0xFFFFFFFFull, b_hi = b >> 32;
  const uint64_t lo_lo = a_lo * b_lo;
  const uint64_t hi_lo = a_hi * b_lo;
  const uint64_t lo_hi = a_lo * b_hi;
  const uint64_t hi_hi = a_hi * b_hi;
  const uint64_t mid = (lo_lo >> 32) + (hi_lo & 0xFFFFFFFFull) + (lo_hi & 0xFFFFFFFFull);
  *lo = (lo_lo & 0xFFFFFFFFull) | (mid << 32);
  *hi = (hi_lo >> 32) + (lo_hi >> 32) + hi_hi + (mid >> 32);
}

/* floor((hi * 2^64 + lo) / d), requires hi < d (the quotient fits 64 bits); d < 2^63 */
AVSC_INLINE uint64_t avsc_udiv128_64(uint64_t hi, uint64_t lo, uint64_t d)
{
  uint64_t r = hi, q = 0;
  int i;
  for (i = 63; i >= 0; i--) {
    r = (r << 1) | ((lo >> i) & 1);
    q <<= 1;
    if (r >= d) { r -= d; q |= 1; }
  }
  return q;
}

/* floor(frames * rate * den / num), frames >= 0, num > 0; saturated to 0x7FFFFFFFFFFFFFFF */
AVSC_INLINE uint64_t avsc_samples_from_frames_u(uint64_t frames, uint64_t rate, uint64_t den, uint64_t num)
{
  const uint64_t kMax = 0x7FFFFFFFFFFFFFFFull;
  const uint64_t R = rate * den;   /* rate < 2^31, den < 2^32 */
  const uint64_t q = R / num;
  const uint64_t r = R % num;
  const uint64_t a = frames / num;
  const uint64_t b = frames % num;
  const uint64_t rest = a * r + (b * r) / num;   /* b, r < num < 2^32: b*r < 2^64; rest <= frames */
  if (q != 0 && frames > (kMax - rest) / q)
    return kMax;
  return frames * q + rest;
}

/* floor(samples * num / (den * rate)) for samples >= 0; saturated to 0x7FFFFFFF */
AVSC_INLINE uint64_t avsc_frames_from_samples_u(uint64_t samples, uint64_t num, uint64_t den, uint64_t rate)
{
  const uint64_t kMaxS64 = 0x7FFFFFFFFFFFFFFFull;
  const uint64_t kMaxInt = 0x7FFFFFFFull;
  const uint64_t d = den * rate;   /* den < 2^32, rate < 2^31: d < 2^63 */
  uint64_t frames;
  if (samples <= kMaxS64 / num) {  /* samples * num fits 63 bits: plain division */
    frames = (samples * num) / d;
  } else {
    uint64_t hi, lo;
    avsc_umul64_wide(samples, num, &hi, &lo);
    frames = (hi >= d) ? kMaxInt : avsc_udiv128_64(hi, lo, d);
  }
  return frames > kMaxInt ? kMaxInt : frames;
}

AVSC_INLINE int64_t avs_audio_samples_from_frames(const AVS_VideoInfo * p, int64_t frames)
{
  /* no video (width 0), no frame rate or no audio give 0, as VideoInfo::AudioSamplesFromFrames */
  uint64_t mag;
  if (!p->fps_numerator || p->width == 0 || p->audio_samples_per_second <= 0)
    return 0;
  /* negative frames: truncation towards zero; the magnitude of INT64_MIN is 2^63, exact in uint64 */
  if (frames < 0) {
    const uint64_t abs_frames = (frames == (-0x7FFFFFFFFFFFFFFFll - 1)) ? 0x8000000000000000ull : (uint64_t)(-frames);
    mag = avsc_samples_from_frames_u(abs_frames, (uint64_t)p->audio_samples_per_second, p->fps_denominator, p->fps_numerator);
    return -(int64_t)mag;
  }
  mag = avsc_samples_from_frames_u((uint64_t)frames, (uint64_t)p->audio_samples_per_second, p->fps_denominator, p->fps_numerator);
  return (int64_t)mag;
}

AVSC_INLINE int avs_frames_from_audio_samples(const AVS_VideoInfo * p, int64_t samples)
{
  /* no frame rate, no audio, or sample rate <= 0 give 0, as VideoInfo::FramesFromAudioSamples */
  uint64_t mag;
  if (!p->fps_numerator || !p->fps_denominator || p->audio_samples_per_second <= 0)
    return 0;
  if (samples < 0) {
    const uint64_t abs_samples = (samples == (-0x7FFFFFFFFFFFFFFFll - 1)) ? 0x8000000000000000ull : (uint64_t)(-samples);
    mag = avsc_frames_from_samples_u(abs_samples, p->fps_numerator, p->fps_denominator, (uint64_t)p->audio_samples_per_second);
    return -(int)mag;
  }
  mag = avsc_frames_from_samples_u((uint64_t)samples, p->fps_numerator, p->fps_denominator, (uint64_t)p->audio_samples_per_second);
  return (int)mag;
}

AVSC_INLINE int64_t avs_audio_samples_from_bytes(const AVS_VideoInfo * p, int64_t bytes)
        { return bytes / avs_bytes_per_audio_sample(p); }

AVSC_INLINE int64_t avs_bytes_from_audio_samples(const AVS_VideoInfo * p, int64_t samples)
        { return samples * avs_bytes_per_audio_sample(p); }

AVSC_INLINE int avs_audio_channels(const AVS_VideoInfo * p)
        { return p->nchannels; }

AVSC_INLINE int avs_sample_type(const AVS_VideoInfo * p)
        { return p->sample_type;}

// useful mutator
// Note: these are video format properties, neither frame properties, nor system properties
AVSC_INLINE void avs_set_property(AVS_VideoInfo * p, int property)
        { p->image_type|=property; }

AVSC_INLINE void avs_clear_property(AVS_VideoInfo * p, int property)
        { p->image_type&=~property; }

AVSC_INLINE void avs_set_field_based(AVS_VideoInfo * p, int isfieldbased)
        { if (isfieldbased) p->image_type|=AVS_IT_FIELDBASED; else p->image_type&=~AVS_IT_FIELDBASED; }

AVSC_INLINE void avs_set_fps(AVS_VideoInfo * p, unsigned numerator, unsigned denominator)
{
    unsigned x=numerator, y=denominator;
    while (y) {   // find gcd
      unsigned t = x%y; x = y; y = t;
    }
    p->fps_numerator = numerator/x;
    p->fps_denominator = denominator/x;
}

#ifndef AVSC_NO_DECLSPEC
// this inline function is calling an API function
AVSC_INLINE int avs_is_same_colorspace(const AVS_VideoInfo * x, const AVS_VideoInfo * y)
{
        return (x->pixel_type == y->pixel_type)
                || (avs_is_yv12(x) && avs_is_yv12(y));
}
#endif

// AviSynth+ extensions
AVSC_API(int, avs_is_rgb48)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_rgb64)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_yuv444p16)(const AVS_VideoInfo * p); // deprecated, use avs_is_yuv444
AVSC_API(int, avs_is_yuv422p16)(const AVS_VideoInfo * p); // deprecated, use avs_is_yuv422
AVSC_API(int, avs_is_yuv420p16)(const AVS_VideoInfo * p); // deprecated, use avs_is_yuv420
AVSC_API(int, avs_is_y16)(const AVS_VideoInfo * p); // deprecated, use avs_is_y
AVSC_API(int, avs_is_yuv444ps)(const AVS_VideoInfo * p); // deprecated, use avs_is_yuv444
AVSC_API(int, avs_is_yuv422ps)(const AVS_VideoInfo * p); // deprecated, use avs_is_yuv422
AVSC_API(int, avs_is_yuv420ps)(const AVS_VideoInfo * p); // deprecated, use avs_is_yuv420
AVSC_API(int, avs_is_y32)(const AVS_VideoInfo * p); // deprecated, use avs_is_y

AVSC_API(int, avs_is_444)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_422)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_420)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_y)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_yuva)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_planar_rgb)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_planar_rgba)(const AVS_VideoInfo * p);

AVSC_API(int, avs_num_components)(const AVS_VideoInfo * p);

AVSC_API(int, avs_component_size)(const AVS_VideoInfo * p);

AVSC_API(int, avs_bits_per_component)(const AVS_VideoInfo * p);

// V10
AVSC_API(bool, avs_is_channel_mask_known)(const AVS_VideoInfo* p);

AVSC_API(void, avs_set_channel_mask)(const AVS_VideoInfo* p, bool isChannelMaskKnown, unsigned int dwChannelMask);

AVSC_API(unsigned int, avs_get_channel_mask)(const AVS_VideoInfo* p);

// V13
AVSC_API(int, avs_is_440)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_ya)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_410)(const AVS_VideoInfo * p);

AVSC_API(int, avs_is_411)(const AVS_VideoInfo * p);

// V15: sample type
// 16 bit float (half) samples; avs_bits_per_component returns 16 for them, as for 16 bit integer
AVSC_API(int, avs_is_float16)(const AVS_VideoInfo * p);

// float samples, 32 or 16 bit
AVSC_API(int, avs_is_float_sample)(const AVS_VideoInfo * p);

// end of Avisynth+ specific

/////////////////////////////////////////////////////////////////////
//
// AVS_VideoFrame
//

// VideoFrameBuffer holds information about a memory block which is used
// for video data.  For efficiency, instances of this class are not deleted
// when the refcount reaches zero; instead they're stored in a linked list
// to be reused.  The instances are deleted when the corresponding AVS
// file is closed.

// DEPRECATION WARNING
// Note: The V12 API will only define
// typedef struct AVS_VideoFrame AVS_VideoFrame;
// without including any internals of AVS_VideoFrame and AVS_VideoFrameBuffer.

// AVS_VideoFrameBuffer is laid out identically to VideoFrameBuffer
// DO NOT USE THIS STRUCTURE DIRECTLY
typedef struct AVS_VideoFrameBuffer {
  BYTE * data;
  int data_size;
  // sequence_number is incremented every time the buffer is changed, so
  // that stale views can tell they're no longer valid.
  volatile long sequence_number;

  volatile long refcount;

  void* device; // avs+
} AVS_VideoFrameBuffer;

// VideoFrame holds a "window" into a VideoFrameBuffer.

// AVS_VideoFrame is laid out identically to VideoFrame
// DO NOT USE THIS STRUCTURE DIRECTLY
// In V11 header a leading '_' was added to member names intentionally.
// Stop direct access and use avs_get_xxx API calls instead!
typedef struct AVS_VideoFrame {
  volatile long _refcount;
  AVS_VideoFrameBuffer * _vfb;
  int _offset;
  // DO NOT USE THEM DIRECTLY
  // Use avs_get_pitch_p, avs_get_row_size_p, avs_get_height_p
  int _pitch, _row_size, _height;
  int _offsetU, _offsetV;
  int _pitchUV;  // U&V offsets are from top of picture.
  int _row_sizeUV, _heightUV; // for Planar RGB offsetU, offsetV is for the 2nd and 3rd Plane.
                            // for Planar RGB pitchUV and row_sizeUV = 0, because when no VideoInfo (MakeWriteable)
                            // the decision on existence of UV is checked by zero pitch
  // AVS+ extension, avisynth.h: class does not break plugins if appended here
  int _offsetA;
  int _pitchA, _row_sizeA; // 4th alpha plane support, pitch and row_size is 0 is none
  void* _properties; // interface V8: frame properties
  // DO NOT USE DIRECTLY
  // Use avs_video_frame_get_pixel_type (and avs_video_frame_amend_pixel_type in special cases)
  int _pixel_type; // Interface V10: an automatically maintained copy from AVS_VideoInfo
} AVS_VideoFrame;

// Access functions for AVS_VideoFrame
AVSC_API(int, avs_get_pitch_p)(const AVS_VideoFrame * p, int plane);

AVSC_API(int, avs_get_row_size_p)(const AVS_VideoFrame * p, int plane);

AVSC_API(int, avs_get_height_p)(const AVS_VideoFrame * p, int plane);

AVSC_API(const BYTE *, avs_get_read_ptr_p)(const AVS_VideoFrame * p, int plane);

AVSC_API(int, avs_is_writable)(const AVS_VideoFrame * p);

// V9
AVSC_API(int, avs_is_property_writable)(const AVS_VideoFrame* p);

AVSC_API(BYTE *, avs_get_write_ptr_p)(const AVS_VideoFrame * p, int plane);

AVSC_API(void, avs_release_video_frame)(AVS_VideoFrame *);
// makes a shallow copy of a video frame
AVSC_API(AVS_VideoFrame *, avs_copy_video_frame)(AVS_VideoFrame *);

// V10
AVSC_API(int, avs_video_frame_get_pixel_type)(const AVS_VideoFrame* p);

AVSC_API(void, avs_video_frame_amend_pixel_type)(AVS_VideoFrame* p, int new_pixel_type);

#ifndef AVSC_NO_DECLSPEC
#ifdef AVSC_ALLOW_DEPRECATED
// Old inline helper functions which are named differently but eventually call API.
// Deprecated. If possible, do not use them any more
// Get data for plane AVS_DEFAULT_PLANE (Y or packed rgb):
AVSC_INLINE int avs_get_pitch(const AVS_VideoFrame * p) { return avs_get_pitch_p(p, AVS_DEFAULT_PLANE); }
AVSC_INLINE int avs_get_row_size(const AVS_VideoFrame * p) { return avs_get_row_size_p(p, AVS_DEFAULT_PLANE); }
AVSC_INLINE int avs_get_height(const AVS_VideoFrame * p) { return avs_get_height_p(p, AVS_DEFAULT_PLANE); }
AVSC_INLINE const BYTE* avs_get_read_ptr(const AVS_VideoFrame * p) { return avs_get_read_ptr_p(p, AVS_DEFAULT_PLANE); }
AVSC_INLINE BYTE* avs_get_write_ptr(const AVS_VideoFrame * p) { return avs_get_write_ptr_p(p, AVS_DEFAULT_PLANE); }
// named alternatively:
AVSC_INLINE void avs_release_frame(AVS_VideoFrame* f) { avs_release_video_frame(f); }
AVSC_INLINE AVS_VideoFrame* avs_copy_frame(AVS_VideoFrame* f) { return avs_copy_video_frame(f); }
#endif
#endif

// Interface V8: frame properties
// AVS_Map is just a placeholder for AVSMap
typedef struct AVS_Map {
  void* data;
} AVS_Map;


/////////////////////////////////////////////////////////////////////
//
// AVS_Value
//

// Treat AVS_Value as a fat pointer.  That is use avs_copy_value
// and avs_release_value appropriately as you would if AVS_Value was
// a pointer.

// To maintain source code compatibility with future versions of the
// avisynth_c API don't use the AVS_Value directly.  Use the helper
// functions below.

// AVS_Value type, values match C++ AvsValueType
enum {
  AVS_VALUE_TYPE_UNDEFINED = 'v', // void, undefined value
  AVS_VALUE_TYPE_BOOL = 'b',      // boolean
  AVS_VALUE_TYPE_INT = 'i',       // 32 bit integer
  AVS_VALUE_TYPE_LONG = 'l',      // 64 bit integer
  AVS_VALUE_TYPE_FLOAT = 'f',     // 32 bit floating point
  AVS_VALUE_TYPE_DOUBLE = 'd',    // 64 bit floating point
  AVS_VALUE_TYPE_STRING = 's',    // string (const char *)
  AVS_VALUE_TYPE_CLIP = 'c',      // clip
  AVS_VALUE_TYPE_FUNCTION = 'n',  // function, call it with avs_invoke3 (v14)
  AVS_VALUE_TYPE_ARRAY = 'a',     // array of AVS_Value
  AVS_VALUE_TYPE_ERROR = 'e'      // error message string, C interface only
};

// AVS_Value is laid out identically to AVSValue
typedef struct AVS_Value AVS_Value;
struct AVS_Value {
  short type;  // 'a'rray, 'c'lip, 'b'ool, 'i'nt, 'f'loat, 'd'ouble, 's'tring, 'v'oid, or 'l'ong, or fu'n'ction
               // for some function 'e'rror
               // 'A': an array of more than 32767 elements (made by the core). Only the API sees it as an
               // array: avs_val_is_array, avs_get_array_size, avs_get_array_elt, avs_val_get_type
  short array_size; // 'A': 32767, not the size
  // sizeof(AVS_Value): 16 on 64 bit (4 unused bytes before the union), 8 on 32 bit (no spare bytes)
  union {
    void * clip; // do not use directly, use avs_take_clip
    char boolean;
    int integer;
    float floating_pt;
    const char * string;
    const AVS_Value * array;
    void * function; // do not use directly, call it with avs_invoke3 (v14)
#if UINTPTR_MAX >= 0xffffffffffffffff
    // if ever, only x64 will support. It breaks struct size on 32 bit
    int64_t longlong; // 8 bytes
    double double_pt; // 8 bytes
#else
    // 32 bit support workaround, pointers dont't break struct size on 32 bit
    int64_t *longlong_ptr;
    double *double_pt_ptr;
#endif
  } d;
};

// AVS_Value should be initialized with avs_void.
// Should also set to avs_void after the value is released
// with avs_copy_value.  Consider it the equivalent of setting
// a pointer to NULL
static const AVS_Value avs_void = {'v', 0, {0}};
// see also avs_set_to_void v11 API

/*******************************
* AVS_Value copy through API
*******************************/
// requires avs_release_value! Can deep copy dyn_arrays.
AVSC_API(void, avs_copy_value)(AVS_Value * dest, AVS_Value src);

/*******************************
* AVS_Value release through API
*******************************/
AVSC_API(void, avs_release_value)(AVS_Value);

/*************************************************
* AVS_Value -> AVS_Clip get reference through API
*************************************************/
// requires avs_release_clip!
AVSC_API(AVS_Clip *, avs_take_clip)(AVS_Value, AVS_ScriptEnvironment *);

/****************************************************************************
* AVS_Value type testers avs_is_xxxx ("baked" inline code) - NOT through API
****************************************************************************/
// char constants also in AVS_VALUE_TYPE_xxxx enum
AVSC_INLINE int avs_defined(AVS_Value v) { return v.type != 'v'; }
AVSC_INLINE int avs_is_clip(AVS_Value v) { return v.type == 'c'; }
AVSC_INLINE int avs_is_bool(AVS_Value v) { return v.type == 'b'; }
// v11: changed: for 32-bit 'int' or 64-bit 'long' as well
AVSC_INLINE int avs_is_int(AVS_Value v) { return v.type == 'i' || v.type == 'l'; }
// v11: new: for strict 64-bit 'long' content only
AVSC_INLINE int avs_is_long_strict(AVS_Value v) { return v.type == 'l'; }
// v11: changed: for 'double' and 'l'ong along with 'float' and 'int'
AVSC_INLINE int avs_is_float(AVS_Value v) { return v.type == 'd' || v.type == 'f' || v.type == 'i' || v.type == 'l'; }
// v11: new: for strict 64-bit 'long' content only
AVSC_INLINE int avs_is_floatf_strict(AVS_Value v) { return v.type == 'f'; }
AVSC_INLINE int avs_is_string(AVS_Value v) { return v.type == 's'; }
// Arrays of more than 32767 elements (type 'A') are not arrays for the inline avs_is_array and avs_array_size:
// use avs_val_is_array and avs_get_array_size
AVSC_INLINE int avs_is_array(AVS_Value v) { return v.type == 'a'; }
AVSC_INLINE int avs_is_error(AVS_Value v) { return v.type == 'e'; }
// Intentionally no inline for function type, use the API
//AVSC_INLINE int avs_is_function(AVS_Value v) { return v.type == 'n'; }

/****************************************************************************
* AVS_Value type testers avs_val_is_xxxx (API)
****************************************************************************/
AVSC_API(int, avs_val_defined)(AVS_Value v);
AVSC_API(int, avs_val_is_clip)(AVS_Value v);
AVSC_API(int, avs_val_is_bool)(AVS_Value v);
// v11: changed: for 32-bit 'int' or 64-bit 'long' as well
AVSC_API(int, avs_val_is_int)(AVS_Value v);
// v11: new: for strict 64-bit 'long' content only
AVSC_API(int, avs_val_is_long_strict)(AVS_Value v);
// v11: changed: for 'double' and 'l'ong along with 'float' and 'int'
AVSC_API(int, avs_val_is_float)(AVS_Value v);
// v11: new: for strict 32-bit 'float' content only
AVSC_API(int, avs_val_is_floatf_strict)(AVS_Value v);
AVSC_API(int, avs_val_is_string)(AVS_Value v);
AVSC_API(int, avs_val_is_array)(AVS_Value v);
AVSC_API(int, avs_val_is_error)(AVS_Value v);
// v14: function type PFunction in c++ API
AVSC_API(int, avs_val_is_function)(AVS_Value v); // v14
// v14: returns the type as one of the AVS_VALUE_TYPE_xxx constants, like C++ AVSValue::GetType
AVSC_API(int, avs_val_get_type)(AVS_Value v);

/***********************************************************
* AVS_Value getters ("baked" inline code) - NOT through API
***********************************************************/
AVSC_INLINE int avs_as_bool(AVS_Value v) { return v.d.boolean; }
// v11: avs_as_int also valid for 64-bit 'l'ong, but it gets truncated
AVSC_INLINE int avs_as_int(AVS_Value v)
{
  // we'll return a casted int64_t as-is
#if UINTPTR_MAX >= 0xffffffffffffffff
  return v.type == 'l' ? (int)v.d.longlong : v.d.integer;
#else
  return v.type == 'l' ? (int)*v.d.longlong_ptr : v.d.integer;
#endif
}
// v11: new, returns true 64 bit value, even for 32 bit content
AVSC_INLINE int64_t avs_as_long(AVS_Value v)
{
#if UINTPTR_MAX >= 0xffffffffffffffff
  return v.type == 'l' ? v.d.longlong : v.d.integer;
#else
  return v.type == 'l' ? *v.d.longlong_ptr : v.d.integer;
#endif
}
AVSC_INLINE const char * avs_as_string(AVS_Value v)
        { return avs_is_error(v) || avs_is_string(v) ? v.d.string : 0; }

// v11: Extended for 'double' and 'l'ong
AVSC_INLINE double avs_as_float(AVS_Value v)
{
#if UINTPTR_MAX >= 0xffffffffffffffff
  return v.type == 'i' ? v.d.integer : v.type=='l' ? v.d.longlong : v.type == 'd' ? v.d.double_pt : v.d.floating_pt;
#else
  return v.type == 'i' ? v.d.integer : v.type == 'l' ? *v.d.longlong_ptr : v.type == 'd' ? *v.d.double_pt_ptr : v.d.floating_pt;
#endif
}
AVSC_INLINE const char * avs_as_error(AVS_Value v)
        { return avs_is_error(v) ? v.d.string : 0; }
AVSC_INLINE const AVS_Value * avs_as_array(AVS_Value v)
        { return v.d.array; }

/***********************************************************
* AVS_Value getters - using API v11
***********************************************************/
// API versions of the above. The AVS_Value is passed by reference everywhere
AVSC_API(int, avs_get_as_bool)(AVS_Value v);
AVSC_API(AVS_Clip *, avs_get_as_clip)(AVS_Value v, AVS_ScriptEnvironment* env); // similar to avs_take_clip
AVSC_API(int, avs_get_as_int)(AVS_Value v);
AVSC_API(int64_t, avs_get_as_long)(AVS_Value v);
AVSC_API(const char*, avs_get_as_string)(AVS_Value v);
AVSC_API(double, avs_get_as_float)(AVS_Value v);
AVSC_API(const char*, avs_get_as_error)(AVS_Value v);
AVSC_API(const AVS_Value*, avs_get_as_array)(AVS_Value v);
// v14: no getter for function type. The AVS_Value itself is the function handle,
// pass it to avs_invoke3; copy with avs_copy_value, release with avs_release_value.

/***********************************************************
* AVS_Value array access - using API v11
***********************************************************/
AVSC_API(AVS_Value, avs_get_array_elt)(AVS_Value v, int index);
AVSC_API(int, avs_get_array_size)(AVS_Value v);

/***********************************************************
* AVS_Value array access - ("baked" inline code) - NOT through API
***********************************************************/
AVSC_INLINE int avs_array_size(AVS_Value v)
        { return avs_is_array(v) ? v.array_size : 1; }
AVSC_INLINE AVS_Value avs_array_elt(AVS_Value v, int index)
        { return avs_is_array(v) ? v.d.array[index] : v; }

/*******************************
* AVS_Value setters through API
*******************************/
AVSC_API(void, avs_set_to_clip)(AVS_Value*, AVS_Clip*);
// v11 provides setter APIs for all types beyond 'clip'
AVSC_API(void, avs_set_to_error)(AVS_Value*, const char* v0);
AVSC_API(void, avs_set_to_bool)(AVS_Value*, int v0);
AVSC_API(void, avs_set_to_int)(AVS_Value*, int v0);
AVSC_API(void, avs_set_to_float)(AVS_Value*, float v0);
AVSC_API(void, avs_set_to_string)(AVS_Value*, const char* v0);
AVSC_API(void, avs_set_to_double)(AVS_Value*, double d); // requires avs_release_value, especially on 32 bit proc
AVSC_API(void, avs_set_to_long)(AVS_Value*, int64_t l); // requires avs_release_value, especially on 32 bit proc
AVSC_API(void, avs_set_to_array)(AVS_Value*, AVS_Value* src, int size); // requires avs_release_value, multi-nested deep copied arrays
AVSC_API(void, avs_set_to_void)(AVS_Value*); // void
// v14: no setter for function type, use avs_copy_value on an existing function value
/***********************************************************
* AVS_Value setters ("baked" inline code) - NOT through API
***********************************************************/
// Each of these inline 'baked code' setters has API counterparts:
// avs_set_to_error, avs_set_to_bool, avs_set_to_int, avs_set_to_string, avs_set_to_float.
// Only use these functions on an AVS_Value that does not already have
// an active value.  Remember, treat AVS_Value as a fat pointer.
// These do not require avs_release_value
AVSC_INLINE AVS_Value avs_new_value_bool(int v0)
        { AVS_Value v; v.type = 'b'; v.d.boolean = v0 == 0 ? 0 : 1; return v; }
AVSC_INLINE AVS_Value avs_new_value_int(int v0)
        { AVS_Value v; v.type = 'i'; v.d.integer = v0; return v; }
AVSC_INLINE AVS_Value avs_new_value_string(const char * v0)
        { AVS_Value v; v.type = 's'; v.d.string = v0; return v; }
AVSC_INLINE AVS_Value avs_new_value_float(float v0)
        { AVS_Value v; v.type = 'f'; v.d.floating_pt = v0; return v;}
AVSC_INLINE AVS_Value avs_new_value_error(const char * v0)
        { AVS_Value v; v.type = 'e'; v.d.string = v0; return v; }
// Lightweight wrapper, allocates nothing: it only points to the caller's array of 'size' elements.
// Do not call avs_release_value on it (would free the caller's array), elements are not copied
// or reference counted, the array must outlive the use of the returned value.
// Typical use: assembling 'args' for avs_invoke/avs_invoke2/avs_invoke3, the core copies it for the call.
// See also the allocating variant avs_set_to_array (deep copy, must be released with avs_release_value).
AVSC_INLINE AVS_Value avs_new_value_array(AVS_Value * v0, int size)
        { AVS_Value v; v.type = 'a'; v.d.array = v0; v.array_size = (short)size; return v; }
// v14: intentionally no inline for function type, see avs_copy_value
/***********************************************************
* AVS_Value setters - inline wrappers using API
***********************************************************/
#ifndef AVSC_NO_DECLSPEC
// Use avs_release_value / avs_copy_value
AVSC_INLINE AVS_Value avs_new_value_clip(AVS_Clip* v0)
        { AVS_Value v; avs_set_to_clip(&v, v0); return v; }
#endif
/***********************************************************
* AVS_Value setters - inline wrappers using API v11
* None of them. For Avisynth arrays, 64 bit long and double use API
***********************************************************/
// No avs_new_value_double => use avs_set_to_double API instead
// No avs_new_value_long => use avs_set_to_long API instead
// for arrays use avs_set_to_array API call for Avisynth deep smart arrays

/////////////////////////////////////////////////////////////////////
//
// AVS_Clip
//

AVSC_API(void, avs_release_clip)(AVS_Clip *);
AVSC_API(AVS_Clip *, avs_copy_clip)(AVS_Clip *);

AVSC_API(const char *, avs_clip_get_error)(AVS_Clip *); // return 0 if no error

AVSC_API(const AVS_VideoInfo *, avs_get_video_info)(AVS_Clip *);

AVSC_API(int, avs_get_version)(AVS_Clip *);

AVSC_API(AVS_VideoFrame *, avs_get_frame)(AVS_Clip *, int n);
// The returned video frame must be released with avs_release_video_frame

AVSC_API(int, avs_get_parity)(AVS_Clip *, int n);
// return field parity if field_based, else parity of first field in frame

AVSC_API(int, avs_get_audio)(AVS_Clip *, void * buf,
                             int64_t start, int64_t count);
// start and count are in samples

AVSC_API(int, avs_set_cache_hints)(AVS_Clip *,
                                   int cachehints, int frame_range);

// This is the callback type used by avs_add_function
typedef AVS_Value (AVSC_CC * AVS_ApplyFunc)
                        (AVS_ScriptEnvironment *, AVS_Value args, void * user_data);

// v11 alternative of avs_add_function with return value by reference
// This is the callback type used by avs_add_function_r
typedef void(AVSC_CC* AVS_ApplyFuncR)
(AVS_ScriptEnvironment*, AVS_Value* ret, AVS_Value args, void* user_data);

typedef struct AVS_FilterInfo AVS_FilterInfo;
struct AVS_FilterInfo
{
  // these members should not be modified outside of the AVS_ApplyFunc or AVS_ApplyFuncR callback
  AVS_Clip * child;
  AVS_VideoInfo vi;
  AVS_ScriptEnvironment * env;
  AVS_VideoFrame * (AVSC_CC * get_frame)(AVS_FilterInfo *, int n);
  int (AVSC_CC * get_parity)(AVS_FilterInfo *, int n);
  int (AVSC_CC * get_audio)(AVS_FilterInfo *, void * buf,
                                  int64_t start, int64_t count);
  int (AVSC_CC * set_cache_hints)(AVS_FilterInfo *, int cachehints,
                                        int frame_range);
  void (AVSC_CC * free_filter)(AVS_FilterInfo *);

  // Should be set when ever there is an error to report.
  // It is cleared before any of the above methods are called
  const char * error;
  // this is to store whatever and may be modified at will
  void * user_data;
};

// Create a new filter
// 'fi' is set to point to the AVS_FilterInfo so that you can
//   modify it once it is initialized.
// 'store_child' should generally be set to true.  If it is not
//   set then ALL methods (the function pointers) must be defined
// If it is set then you do not need to worry about freeing the child
//    clip.
AVSC_API(AVS_Clip *, avs_new_c_filter)(AVS_ScriptEnvironment * e,
                                       AVS_FilterInfo * * fi,
                                       AVS_Value child, int store_child);

/////////////////////////////////////////////////////////////////////
//
// AVS_ScriptEnvironment
//

// For GetCPUFlags.

// Intel/AMD x86/x86-64 flags

// start with enum, until we reach 32-bit limit
enum {
                                /* slowest CPU to support extension */
  AVS_CPU_FORCE = 0x01,   // N/A
  AVS_CPU_FPU = 0x02,   // 386/486DX
  AVS_CPU_MMX = 0x04,   // P55C, K6, PII
  AVS_CPU_INTEGER_SSE = 0x08,   // PIII, Athlon
  AVS_CPU_SSE = 0x10,   // PIII, Athlon XP/MP
  AVS_CPU_SSE2 = 0x20,   // PIV, Hammer
  AVS_CPU_3DNOW = 0x40,   // K6-2
  AVS_CPU_3DNOW_EXT = 0x80,   // Athlon
  AVS_CPU_X86_64 = 0xA0,   // Hammer (note: equiv. to 3DNow + SSE2,
                                 // which only Hammer will have anyway)
  AVS_CPUF_SSE3 = 0x100,   //  PIV+, K8 Venice
  AVS_CPUF_SSSE3 = 0x200,   //  Core 2
  AVS_CPUF_SSE4 = 0x400,   //  Penryn, Wolfdale, Yorkfield
  AVS_CPUF_SSE4_1 = 0x400,
  AVS_CPUF_AVX = 0x800,   //  Sandy Bridge, Bulldozer
  AVS_CPUF_SSE4_2 = 0x1000,   //  Nehalem
  // AVS+
  AVS_CPUF_AVX2 = 0x2000,   //  Haswell
  AVS_CPUF_FMA3 = 0x4000,
  AVS_CPUF_F16C = 0x8000,
  AVS_CPUF_MOVBE = 0x10000,   // Big Endian Move
  AVS_CPUF_POPCNT = 0x20000,
  AVS_CPUF_AES = 0x40000,
  AVS_CPUF_FMA4 = 0x80000,

  // AVX-512
  AVS_CPUF_AVX512F = 0x100000,    // F Foundation.
  AVS_CPUF_AVX512DQ = 0x200000,    // DQ (Double/Quad granular) Instructions
  AVS_CPUF_AVX512PF = 0x400000,    // PF Prefetch
  AVS_CPUF_AVX512ER = 0x800000,    // ER Exponential and Reciprocal
  AVS_CPUF_AVX512CD = 0x1000000,   // CD Conflict Detection
  AVS_CPUF_AVX512BW = 0x2000000,   // BW (Byte/Word granular) Instructions
  AVS_CPUF_AVX512VL = 0x4000000,   // VL (128/256 Vector Length) Extensions
  AVS_CPUF_AVX512IFMA = 0x8000000,   // IFMA integer 52 bit
  AVS_CPUF_AVX512VBMI = 0x10000000,  // VBMI, byte/word shuffling, sign/zero extension, and general pixel manipulation
  // Group feature flags for convenience: checking a single flag for "base" and "fast" AVX512 feature sets.
  AVS_CPUF_AVX512_BASE = 0x20000000,  // F, CD, BW, DQ, VL all set.
  AVS_CPUF_AVX512_FAST = 0x40000000,   // Base + VNNI, VBMI, VBMI2, BITALG, VPOPCNTDQ. Spec detection logic excludes older/throttling models that also have these features.
  // Last 32-bit flag reserved for future use:
  // AVS_CPUF_AVX10    = 0x80000000LL; // AVX10 as one flag, version query needed in distinct function.

  // The enum must stop here to remain compatible with a 32-bit int/enum.
};

// features beyond the initial 32 bits(0xFFFFFFFF) must be defined as 64 - bit constants
// and can be returned only by avs_get_cpu_flags_ex (which returns int64_t)

// Intel/AMD x86/x86-64 flags (Continued from 32-bit limit)
#define AVS_CPUF_AVX512VNNI             0x00100000000LL
#define AVS_CPUF_AVX512VBMI2            0x00200000000LL
#define AVS_CPUF_AVX512BITALG           0x00400000000LL
#define AVS_CPUF_AVX512VPOPCNTDQ        0x00800000000LL
#define AVS_CPUF_AVX512FP16             0x01000000000LL
#define AVS_CPUF_AVX512BF16             0x02000000000LL

// ARMv8-A flags
enum {
  AVS_CPUF_ARM_NEON = 0x01,
  AVS_CPUF_ARM_DOTPROD = 0x02,
  AVS_CPUF_ARM_SVE2 = 0x04,
  AVS_CPUF_ARM_I8MM = 0x08,
  AVS_CPUF_ARM_SVE2_1 = 0x10,
};


AVSC_API(const char *, avs_get_error)(AVS_ScriptEnvironment *); // return 0 if no error

AVSC_API(int, avs_get_cpu_flags)(AVS_ScriptEnvironment *);
AVSC_API(int64_t, avs_get_cpu_flags_ex)(AVS_ScriptEnvironment *); // V12
AVSC_API(int, avs_check_version)(AVS_ScriptEnvironment *, int version);

AVSC_API(char *, avs_save_string)(AVS_ScriptEnvironment *, const char* s, int length);
AVSC_API_VARARGS(char *, avs_sprintf)(AVS_ScriptEnvironment *, const char * fmt, ...);

AVSC_API(char *, avs_vsprintf)(AVS_ScriptEnvironment *, const char * fmt, va_list val);

// avs_add_function, the callback (apply) returns result as return value (AVS_Value)
AVSC_API(int, avs_add_function)(AVS_ScriptEnvironment *,
                                const char * name, const char * params,
                                AVS_ApplyFunc apply, void * user_data);

// v11 avs_add_function_r, the callback (apply) returns result in byref parameter (AVS_Value *)
AVSC_API(int, avs_add_function_r)(AVS_ScriptEnvironment*,
  const char* name, const char* params,
  AVS_ApplyFuncR apply, void* user_data);

AVSC_API(int, avs_function_exists)(AVS_ScriptEnvironment *, const char * name);

AVSC_API(AVS_Value, avs_invoke)(AVS_ScriptEnvironment *, const char * name,
                               AVS_Value args, const char** arg_names);
// The returned value must be be released with avs_release_value

// v14: no-throw variant of avs_invoke.
// Returns 1 on success, the result in *result must be released with avs_release_value.
// Returns 0 if no function with this name accepts the given arguments, *result is untouched.
// Other errors (error inside the called function) also return 0, avs_get_error tells the reason.
AVSC_API(int, avs_invoke_try)(AVS_ScriptEnvironment *, AVS_Value* result, const char * name,
                              AVS_Value args, const char** arg_names);

// v14: avs_invoke with implicit 'last' value, use avs_void if none.
// The returned value must be be released with avs_release_value.
AVSC_API(AVS_Value, avs_invoke2)(AVS_ScriptEnvironment *, AVS_Value implicit_last, const char * name,
                                 AVS_Value args, const char** arg_names);
// v14: no-throw variant of avs_invoke2, return value and *result as in avs_invoke_try.
AVSC_API(int, avs_invoke2_try)(AVS_ScriptEnvironment *, AVS_Value* result, AVS_Value implicit_last,
                               const char * name, AVS_Value args, const char** arg_names);

// v14: call a function value (avs_val_is_function), e.g. a script function passed
// as an 'n' type parameter to the plugin.
// implicit_last: value for the implicit 'last' clip, use avs_void if none.
// The returned value must be be released with avs_release_value.
// On error it returns an error value and avs_get_error tells the reason.
AVSC_API(AVS_Value, avs_invoke3)(AVS_ScriptEnvironment *, AVS_Value implicit_last, AVS_Value func,
                                 AVS_Value args, const char** arg_names);
// v14: no-throw variant of avs_invoke3.
// Returns 1 on success, the result in *result must be released with avs_release_value.
// Returns 0 if the function cannot be called with the given arguments, *result is untouched.
// Other errors (not a function value, error inside the called function) also return 0,
// avs_get_error tells the reason.
AVSC_API(int, avs_invoke3_try)(AVS_ScriptEnvironment *, AVS_Value* result, AVS_Value implicit_last,
                               AVS_Value func, AVS_Value args, const char** arg_names);

AVSC_API(AVS_Value, avs_get_var)(AVS_ScriptEnvironment *, const char* name);
// The returned value must be be released with avs_release_value

AVSC_API(int, avs_set_var)(AVS_ScriptEnvironment *, const char* name, AVS_Value val);

AVSC_API(int, avs_set_global_var)(AVS_ScriptEnvironment *, const char* name, const AVS_Value val);

//void avs_push_context(AVS_ScriptEnvironment *, int level=0);
//void avs_pop_context(AVS_ScriptEnvironment *);

// partially deprecated, from V8 use avs_new_video_frame_p_a (frame property copy)
AVSC_API(AVS_VideoFrame *, avs_new_video_frame_a)(AVS_ScriptEnvironment *,
                                          const AVS_VideoInfo * vi, int align);
// align should be at least 16 for classic Avisynth
// Avisynth+: any value, Avs+ ensures a minimum alignment if too small align is provided

// no API for these, inline helper functions
#ifndef AVSC_NO_DECLSPEC
// partially deprecated, from V8 use avs_new_video_frame_p (frame property copy)
// this inline function is calling an API function
AVSC_INLINE AVS_VideoFrame * avs_new_video_frame(AVS_ScriptEnvironment * env,
                                     const AVS_VideoInfo * vi)
  {return avs_new_video_frame_a(env,vi,AVS_FRAME_ALIGN);}

// an older compatibility alias
// this inline function is calling an API function
AVSC_INLINE AVS_VideoFrame * avs_new_frame(AVS_ScriptEnvironment * env,
                               const AVS_VideoInfo * vi)
  {return avs_new_video_frame_a(env,vi,AVS_FRAME_ALIGN);}
#endif
// end of inline helper functions

AVSC_API(int, avs_make_writable)(AVS_ScriptEnvironment *, AVS_VideoFrame * * pvf);

// v14: writes a text message onto the frame (like C++ ApplyMessage), e.g. an error message.
// The frame must be writable (avs_make_writable). size: font size in GDI units (*8),
// colors: 0xRRGGBB (converted for YUV formats). bgcolor is not used.
// The message must be UTF-8 encoded on every platform, unlike the C++ ApplyMessage which expects
// the system code page on Windows (for that use ApplyMessageEx with utf8=true).
AVSC_API(void, avs_apply_message)(AVS_ScriptEnvironment *, AVS_VideoFrame * * pvf, const AVS_VideoInfo * vi,
                                  const char * message, int size, int textcolor, int halocolor, int bgcolor);

// V9
AVSC_API(int, avs_make_property_writable)(AVS_ScriptEnvironment*, AVS_VideoFrame** pvf);

AVSC_API(void, avs_bit_blt)(AVS_ScriptEnvironment *, BYTE* dstp, int dst_pitch, const BYTE* srcp, int src_pitch, int row_size, int height);

typedef void (AVSC_CC *AVS_ShutdownFunc)(void* user_data, AVS_ScriptEnvironment * env);
AVSC_API(void, avs_at_exit)(AVS_ScriptEnvironment *, AVS_ShutdownFunc function, void * user_data);

AVSC_API(AVS_VideoFrame *, avs_subframe)(AVS_ScriptEnvironment *, AVS_VideoFrame * src, int rel_offset, int new_pitch, int new_row_size, int new_height);
// The returned video frame must be be released
AVSC_API(AVS_VideoFrame*, avs_subframe_planar)(AVS_ScriptEnvironment*, AVS_VideoFrame* src, int rel_offset, int new_pitch, int new_row_size, int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV);
// The returned video frame must be be released
// see also avs_subframe_planar_a in interface V8

AVSC_API(int, avs_set_memory_max)(AVS_ScriptEnvironment *, int mem);

AVSC_API(int, avs_set_working_dir)(AVS_ScriptEnvironment *, const char * newdir);

// V12
// Acquire a global named lock.
// 'env' is the environment handle, 'name' is the lock identifier (e.g., "fftw").
// Returns 1 on success, 0 on failure.
AVSC_API(int, avs_acquire_global_lock)(AVS_ScriptEnvironment *, const char* name);
// V12
// Release a global named lock.
// 'env' is the environment handle, 'name' is the lock identifier.
AVSC_API(void, avs_release_global_lock)(AVS_ScriptEnvironment *, const char* name);

// avisynth.dll exports this; it's a way to use it as a library, without
// writing an AVS script or without going through AVIFile.
AVSC_API(AVS_ScriptEnvironment *, avs_create_script_environment)(int version);

// This symbol serves as the entry point for the plugin (up to Avisynth 3.7.3, non-64-bit aware)
AVSC_EXPORT
const char* AVSC_CC avisynth_c_plugin_init(AVS_ScriptEnvironment* env);

// This symbol serves as the entry point for the 64-bit aware plugin. Since V11
AVSC_EXPORT
const char* AVSC_CC avisynth_c_plugin_init2(AVS_ScriptEnvironment* env);

// Either one or both must be defined for a plugin
// avisynth_c_plugin_init2 is checked before avisynth_c_plugin_init

AVSC_API(void, avs_delete_script_environment)(AVS_ScriptEnvironment *);

///////////////////////////////////////////////////////////////////////////////
//
// Avisynth+ V8 interface elements
//

AVSC_API(AVS_VideoFrame*, avs_subframe_planar_a)(AVS_ScriptEnvironment*, AVS_VideoFrame* src, int rel_offset, int new_pitch, int new_row_size, int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV, int rel_offsetA);
// The returned video frame must be be released

// Frame property functions: works from V9 (3.7.1), crashed in V8. See the "fixed later" list at the top.
AVSC_API(void, avs_copy_frame_props)(AVS_ScriptEnvironment* p, const AVS_VideoFrame* src, AVS_VideoFrame* dst);
AVSC_API(const AVS_Map*, avs_get_frame_props_ro)(AVS_ScriptEnvironment* p, const AVS_VideoFrame* frame);
AVSC_API(AVS_Map*, avs_get_frame_props_rw)(AVS_ScriptEnvironment* p, AVS_VideoFrame* frame);
AVSC_API(int, avs_prop_num_keys)(AVS_ScriptEnvironment* p, const AVS_Map* map);
AVSC_API(const char*, avs_prop_get_key)(AVS_ScriptEnvironment* p, const AVS_Map* map, int index);
AVSC_API(int, avs_prop_num_elements)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key);

// see AVS_PROPTYPE_... enums
AVSC_API(char, avs_prop_get_type)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key);

// see AVS_GETPROPERROR_... enums
// "error" pointer: before V14 always pass a non-NULL pointer, a failed read with NULL caused crash.
// From V14 with NULL: returns 0/NULL, avs_get_error tells the reason.
AVSC_API(int64_t, avs_prop_get_int)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int index, int* error);
AVSC_API(double, avs_prop_get_float)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int index, int* error);
// Note: avs_prop_get_data was fixed in interface V10 (3.7.3)
AVSC_API(const char*, avs_prop_get_data)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int index, int* error);
AVSC_API(int, avs_prop_get_data_size)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int index, int* error);
// V11
AVSC_API(int, avs_prop_get_data_type_hint)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int index, int* error);
// avs_prop_get_clip: usable from V14, before it returned an invalid AVS_Clip (crash on first use).
// The returned clip must be released with avs_release_clip.
// avs_prop_get_clip, avs_prop_get_frame: *error is set from V14, in V11 (3.7.4, 3.7.5) it was always 0.
AVSC_API(AVS_Clip*, avs_prop_get_clip)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int index, int* error);
AVSC_API(const AVS_VideoFrame*, avs_prop_get_frame)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int index, int* error);
// V11
AVSC_API(int, avs_prop_get_int_saturated)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int index, int* error);
// V11
AVSC_API(float, avs_prop_get_float_saturated)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int index, int* error);

AVSC_API(int, avs_prop_delete_key)(AVS_ScriptEnvironment* p, AVS_Map* map, const char* key);

// see AVS_PROPAPPENDMODE_... enums
AVSC_API(int, avs_prop_set_int)(AVS_ScriptEnvironment* p, AVS_Map* map, const char* key, int64_t i, int append);
AVSC_API(int, avs_prop_set_float)(AVS_ScriptEnvironment* p, AVS_Map* map, const char* key, double d, int append);
AVSC_API(int, avs_prop_set_data)(AVS_ScriptEnvironment* p, AVS_Map* map, const char* key, const char* d, int length, int append);
// v11
// SEE AVS_PROPDATATYPEHINT_... enums
AVSC_API(int, avs_prop_set_data_h)(AVS_ScriptEnvironment* p, AVS_Map* map, const char* key, const char* d, int length, int type, int append);
AVSC_API(int, avs_prop_set_clip)(AVS_ScriptEnvironment* p, AVS_Map* map, const char* key, AVS_Clip* clip, int append);
AVSC_API(int, avs_prop_set_frame)(AVS_ScriptEnvironment* p, AVS_Map* map, const char* key, const AVS_VideoFrame* frame, int append);

AVSC_API(const int64_t*, avs_prop_get_int_array)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int* error);
AVSC_API(const double*, avs_prop_get_float_array)(AVS_ScriptEnvironment* p, const AVS_Map* map, const char* key, int* error);
AVSC_API(int, avs_prop_set_int_array)(AVS_ScriptEnvironment* p, AVS_Map* map, const char* key, const int64_t* i, int size);
AVSC_API(int, avs_prop_set_float_array)(AVS_ScriptEnvironment* p, AVS_Map* map, const char* key, const double* d, int size);

AVSC_API(void, avs_clear_map)(AVS_ScriptEnvironment* p, AVS_Map* map);

// v14: standalone property map, not attached to a frame (like C++ createMap, freeMap).
// Use it with the avs_prop_xxx functions; every map from avs_create_map must be freed with avs_free_map.
// Do not call avs_free_map on a frame's map (avs_get_frame_props_ro/rw).
AVSC_API(AVS_Map*, avs_create_map)(AVS_ScriptEnvironment* p);
AVSC_API(void, avs_free_map)(AVS_ScriptEnvironment* p, AVS_Map* map);

// with frame property source
// a non-NULL prop_src works from V10 (3.7.3), before it crashed
AVSC_API(AVS_VideoFrame*, avs_new_video_frame_p)(AVS_ScriptEnvironment*,
  const AVS_VideoInfo* vi, const AVS_VideoFrame* prop_src);

// with frame property source
AVSC_API(AVS_VideoFrame*, avs_new_video_frame_p_a)(AVS_ScriptEnvironment*,
  const AVS_VideoInfo* vi, const AVS_VideoFrame* prop_src, int align);

// Generic query to ask for various system properties, see AVS_AEP_xxx enums
AVSC_API(size_t, avs_get_env_property)(AVS_ScriptEnvironment*, int avs_aep_prop);

// buffer pool, see AVS_ALLOCTYPE enums
AVSC_API(void *, avs_pool_allocate)(AVS_ScriptEnvironment*, size_t nBytes, size_t alignment, int avs_alloc_type);
AVSC_API(void, avs_pool_free)(AVS_ScriptEnvironment*, void *ptr);

// Interface V8
// Returns TRUE (1) and the requested variable. If the method fails, returns 0 (FALSE) and does not touch 'val'.
// The returned AVS_Value *val value must be be released with avs_release_value only on success
// AVS_Value *val is not caller allocated
AVSC_API(int, avs_get_var_try)(AVS_ScriptEnvironment*, const char* name, AVS_Value* val);

// Interface V8
// Return the value of the requested variable.
// If the variable was not found or had the wrong type,
// return the supplied default value.
AVSC_API(int, avs_get_var_bool)(AVS_ScriptEnvironment*, const char* name, int def);
AVSC_API(int, avs_get_var_int)(AVS_ScriptEnvironment*, const char* name, int def);
AVSC_API(double, avs_get_var_double)(AVS_ScriptEnvironment*, const char* name, double def);
AVSC_API(const char*, avs_get_var_string)(AVS_ScriptEnvironment*, const char* name, const char* def);
AVSC_API(int64_t, avs_get_var_long)(AVS_ScriptEnvironment*, const char* name, int64_t def);


#endif
