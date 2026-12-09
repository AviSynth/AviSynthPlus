// Avisynth v2.6.  Copyright 2002-2009 Ben Rudiak-Gould et al.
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

#include <avisynth.h>
#include "../core/internal.h"
#include "InternalEnvironment.h"
#include "./parser/script.h"
#include <avs/minmax.h>
#include <avs/alignment.h>
#include "strings.h"
#include <avs/cpuid.h>
#include <unordered_set>
#include "bitblt.h"
#include "FilterConstructor.h"
#include "float16_wrap.h"
#include <unordered_map>
#include "PluginManager.h"
#include "../filters/conditional/conditional_reader.h"
#include "MappedList.h"
#include <chrono>
#include <vector>
#include <iostream>
#include <fstream>
#include <sstream>
#include <exception>

#define __STDC_FORMAT_MACROS
#include <inttypes.h>

#ifdef AVS_WINDOWS
    #include <avs/win.h>
    #include <objbase.h>
#else
    #include "avisynth_conf.h"
#if defined(AVS_MACOS)
    #include <mach/host_info.h>
    #include <mach/mach_host.h>
    #include <mach/mach_init.h>
    #include <sys/sysctl.h>
#elif defined(AVS_BSD)
    #include <sys/sysctl.h>
#else
    #include <avs/filesystem.h>
    #include <set>
#if defined(AVS_HAIKU)
    #include <OS.h>
#else
    #include <sys/sysinfo.h>
#endif
#endif
    #include <avs/posix.h>
#endif

#include <string>
#include <cstdio>
#include <cstdarg>
#include <cassert>
#include "MTGuard.h"
#include "cache.h"
#include "info.h" // BitmapFont, font cache
#include <avs/filesystem.h>
#include <clocale>
#include <cmath>
#include <limits>
#include <set>

#include "FilterGraph.h"
#include "DeviceManager.h"
#ifdef AVS_CACHE_EXPERIMENT
// helper/cache_harness statistics, defined in cache.cpp
#include <atomic>
extern std::atomic<unsigned long long> g_mem_allocs, g_mem_shrinks, g_mem_frees, g_mem_peak;
#endif
#include "AVSMap.h"
#include "../convert/frame_prop_enums.h"

#ifndef YieldProcessor // low power spin idle
  #define YieldProcessor() __nop(void)
#endif

class ScriptEnvironment; // forward

/* Global Lock Manager */
class GlobalLockManager
{
public:
  // Get a named mutex. If it doesn't exist, it's created.
  static std::mutex& get_mutex(const std::string& name);

  // Track which environments hold which locks for cleanup.
  static void acquire_lock_for_env(const std::string& name, ScriptEnvironment* env);
  static void release_lock_for_env(const std::string& name, ScriptEnvironment* env);

  // Called when an IScriptEnvironment is destroyed.
  static void on_environment_exit(ScriptEnvironment* env);

private:
  GlobalLockManager() = delete;
  ~GlobalLockManager() = delete;

  static std::map<std::string, std::unique_ptr<std::mutex>> s_namedMutexes;
  static std::mutex s_mutexMapLock; // Protects s_namedMutexes

  static std::map<ScriptEnvironment*, std::set<std::string>> s_envToHeldLocks;
  static std::mutex s_envLocksMapLock; // Protects s_envToHeldLocks
};

std::map<std::string, std::unique_ptr<std::mutex>> GlobalLockManager::s_namedMutexes;
std::mutex GlobalLockManager::s_mutexMapLock;
std::map<ScriptEnvironment*, std::set<std::string>> GlobalLockManager::s_envToHeldLocks;
std::mutex GlobalLockManager::s_envLocksMapLock;

std::mutex& GlobalLockManager::get_mutex(const std::string& name)
{
  std::lock_guard<std::mutex> lock(s_mutexMapLock);
  if (s_namedMutexes.find(name) == s_namedMutexes.end())
  {
    s_namedMutexes[name] = std::make_unique<std::mutex>();
  }
  return *s_namedMutexes[name];
}

void GlobalLockManager::acquire_lock_for_env(const std::string& name, ScriptEnvironment* env)
{
  std::lock_guard<std::mutex> envLock(s_envLocksMapLock);
  s_envToHeldLocks[env].insert(name);
}

void GlobalLockManager::release_lock_for_env(const std::string& name, ScriptEnvironment* env)
{
  std::lock_guard<std::mutex> envLock(s_envLocksMapLock);
  if (s_envToHeldLocks.count(env))
  {
    s_envToHeldLocks[env].erase(name);
    if (s_envToHeldLocks[env].empty())
    {
      s_envToHeldLocks.erase(env);
    }
  }
}

void GlobalLockManager::on_environment_exit(ScriptEnvironment* env)
{
  std::lock_guard<std::mutex> envLock(s_envLocksMapLock);
  auto it = s_envToHeldLocks.find(env);
  if (it != s_envToHeldLocks.end())
  {
    // Note: The actual mutexes are not unlocked here, only the tracking is cleared.
    // A truly stuck mutex requires more complex solutions (e.g., timed_mutex with recovery,
    // or ensuring threads exit gracefully). For Avisynth's use case, clearing the tracking
    // is important to prevent memory leaks in the map.

    // If it tried to call unlock() on a mutex held by another (potentially crashed) thread,
    // that would lead to undefined behavior.By simply removing the tracking entry,
    // we avoid this dangerous operation.
    s_envToHeldLocks.erase(it);
  }
}

extern const AVSFunction Audio_filters[],
                         Combine_filters[],
                         Convert_filters[],
                         Convolution_filters[],
                         Edit_filters[],
                         Field_filters[],
                         Focus_filters[],
                         Fps_filters[],
                         Histogram_filters[],
                         Layer_filters[],
                         Levels_filters[],
                         Misc_filters[],
                         Plugin_functions[],
                         Resample_filters[],
                         Resize_filters[],
                         Script_functions[],
                         Source_filters[],
                         Text_filters[],
                         Transform_filters[],
                         Merge_filters[],
                         Color_filters[],
                         Debug_filters[],
                         Turn_filters[],
                         Conditional_filters[],
                         Conditional_funtions_filters[],
                         Cache_filters[],
                         Greyscale_filters[],
                         Swap_filters[],
                         Overlay_filters[],
                         Exprfilter_filters[],
                         FilterGraph_filters[],
                         Device_filters[]
;


const AVSFunction* const builtin_functions[] = {
                         Audio_filters,
                         Combine_filters,
                         Convert_filters,
                         Convolution_filters,
                         Edit_filters,
                         Field_filters,
                         Focus_filters,
                         Fps_filters,
                         Histogram_filters,
                         Layer_filters,
                         Levels_filters,
                         Misc_filters,
                         Resample_filters,
                         Resize_filters,
                         Script_functions,
                         Source_filters,
                         Text_filters,
                         Transform_filters,
                         Merge_filters,
                         Color_filters,
                         Debug_filters,
                         Turn_filters,
                         Conditional_filters,
                         Conditional_funtions_filters,
                         Plugin_functions,
                         Cache_filters,
                         Overlay_filters,
                         Greyscale_filters,
                         Swap_filters,
                         FilterGraph_filters,
                         Device_filters,
                         Exprfilter_filters
};

// ---- 16 bit float: the central float32 wrap of the built-in functions (core/float16_wrap.h) ----
// Default mode per table; the name lists below override it. Wrap is the safe default: a table or a new
// function not listed here gets 32 bit float when its input is 16 bit float.
static const struct { const AVSFunction* table; Float16WrapMode mode; } float16_table_modes[] = {
  { Audio_filters, Float16WrapMode::None },          // audio only, video passed through
  { Script_functions, Float16WrapMode::None },       // properties (Width, PixelType, IsFloat16...), Eval, Prefetch...
  { Plugin_functions, Float16WrapMode::None },
  { Cache_filters, Float16WrapMode::None },
  { FilterGraph_filters, Float16WrapMode::None },
  { Device_filters, Float16WrapMode::None },
  { Debug_filters, Float16WrapMode::None },          // Null, Echo, Preroll: pass frames through
  { Turn_filters, Float16WrapMode::None },           // moves 2 byte samples
  { Swap_filters, Float16WrapMode::None },           // plane filters: 16 bit float output formats and fill values
  { Field_filters, Float16WrapMode::None },          // moves fields, rows, columns, frames (Bob: the resizers, native)
  { Fps_filters, Float16WrapMode::None },            // frame selection; ConvertFPS: 16 bit float weighted merge (Merge's)
  { Source_filters, Float16WrapMode::None },         // BlankClip, ColorBars: native; Version: below
  { Conditional_filters, Float16WrapMode::None },    // select / evaluate / write props: no pixel work (propShow: Text)
  { Conditional_funtions_filters, Float16WrapMode::None }, // statistics: 16 bit float read as its 32 bit float copy
  { Convert_filters, Float16WrapMode::None },        // ConvertBits, ConvertToXXX: native (convert_float16_wrap); ConvertBackToYUY2: calls ConvertToYUY2
  { Resample_filters, Float16WrapMode::None },       // resizers: 16 bit float loads / stores around the 32 bit float code
  { Merge_filters, Float16WrapMode::None },          // Merge, MergeChroma, MergeLuma: 16 bit float loads / stores
  { Levels_filters, Float16WrapMode::None },         // Levels, Limiter, RGBAdjust: per plane tables; Tweak, MaskHS: 32 bit float code on 16 bit float loads / stores
  { Color_filters, Float16WrapMode::None },          // ColorYUV: per plane tables
  { Greyscale_filters, Float16WrapMode::None },      // Greyscale: YUV per plane tables, RGB the wrap's steps inside
  { Layer_filters, Float16WrapMode::None },          // Layer: window only; ResetMask, Invert: tables; MergeRGB, Show*: copy;
                                                     // Mask, ColorKeyMask, Subtract: 32 bit float code on widened rows
  { Text_filters, Float16WrapMode::None },           // Text, Subtitle, Show*, Info: text rectangle only; ShowCRC32: CRC of the 16 bit float bytes; Compare: no float
  { Transform_filters, Float16WrapMode::None },      // Flip*, Crop: move bytes; AddBorders, Letterbox: 16 bit float fill (r=: the resizers)
  { Combine_filters, Float16WrapMode::None },        // Stack*, ShowFiveVersions, MultiOverlay: move bytes; Animate, ApplyRange: call by name
  { Resize_filters, Float16WrapMode::None },         // ReduceBy2 (all 3): 32 bit float code on widened rows, one rounding
  { Misc_filters, Float16WrapMode::None },           // SkewRows: moves bytes (fill: byte 128); the others: YUY2 only
  { Convolution_filters, Float16WrapMode::None },    // GeneralConvolution: 32 bit float code on a ring of widened rows
  { Edit_filters, Float16WrapMode::None },           // Trim, Splice, Loop...: move frames; Dissolve, Fade*: 16 bit float weighted merge
  { Focus_filters, Float16WrapMode::None },          // Blur, Sharpen, TemporalSoften: 32 bit float code on widened rows; SpatialSoften: YUY2 only
  { Histogram_filters, Float16WrapMode::None },      // 32 bit float drawing on the widened source, source part copied; luma: table
};

struct Float16NameMode { const char* name; Float16WrapMode mode; };
static const Float16NameMode float16_name_modes[] = {
  // only move bytes, in tables that compute pixels otherwise
  { "RemoveAlphaPlane", Float16WrapMode::None },
  // frame properties: no pixel work
  { "propGetAny", Float16WrapMode::None }, { "propGetInt", Float16WrapMode::None },
  { "propGetFloat", Float16WrapMode::None }, { "propGetString", Float16WrapMode::None },
  { "propGetClip", Float16WrapMode::None }, { "propGetDataSize", Float16WrapMode::None },
  { "propNumElements", Float16WrapMode::None }, { "propNumKeys", Float16WrapMode::None },
  { "propGetKeyByIndex", Float16WrapMode::None }, { "propGetType", Float16WrapMode::None },
  { "propGetAsArray", Float16WrapMode::None }, { "propGetAll", Float16WrapMode::None },
  // output formats: these read their 16 bit float format themselves
  { "Version", Float16WrapMode::None },           // 32 bit float text, rounded once (as ColorBars)
  { "Expr", Float16WrapMode::None },              // loads and stores 16 bit float (format="YUV420PH" too)
  { "Overlay", Float16WrapMode::None },           // own 32 bit float pre/post, reads its output= itself
};

Float16WrapInfo GetBuiltinFloat16WrapInfo(const Function* f)
{
  // Called for every built-in function call (script loops too): one hash lookup. The map is built once from the
  // tables (built-in functions are used from these arrays directly, Lookup returns the entry): for each entry
  // its name list mode, else its table mode, else Wrap. Not in the map: a plugin or script function.
  static const std::unordered_map<const Function*, Float16WrapInfo> modes = [] {
    std::unordered_map<const Function*, Float16WrapInfo> m;
    for (const AVSFunction* t : builtin_functions) {
      Float16WrapInfo table_info{ Float16WrapMode::Wrap };
      for (const auto& tm : float16_table_modes)
        if (tm.table == t) table_info = { tm.mode };
      for (const AVSFunction* e = t; !e->empty(); ++e) {
        Float16WrapInfo info = table_info;
        for (const Float16NameMode& nm : float16_name_modes)
          if (streqi(nm.name, e->name)) { info = { nm.mode }; break; }
        m.emplace(static_cast<const Function*>(e), info);
      }
    }
    return m;
  }();
  const auto it = modes.find(f);
  return it == modes.end() ? Float16WrapInfo{ Float16WrapMode::None } : it->second;
}

#if 0
// Global statistics counters
struct {
  unsigned int CleanUps;
  unsigned int Losses;
  unsigned int PlanA1;
  unsigned int PlanA2;
  unsigned int PlanB;
  unsigned int PlanC;
  unsigned int PlanD;
  char tag[36];
} g_Mem_stats = { 0, 0, 0, 0, 0, 0, 0, "CleanUps, Losses, Plan[A1,A2,B,C,D]" };
#endif

const _PixelClip PixelClip;


#ifdef MSVC
// Helper function to count set bits in the processor mask.
template<typename T>
static uint32_t CountSetBits(T bitMask)
{
  uint32_t LSHIFT = sizeof(T) * 8 - 1;
  uint32_t bitSetCount = 0;
  T bitTest = (T)1 << LSHIFT;
  uint32_t i;

  for (i = 0; i <= LSHIFT; ++i)
  {
    bitSetCount += ((bitMask & bitTest) ? 1 : 0);
    bitTest /= 2;
  }

  return bitSetCount;
}
#endif

static size_t GetNumPhysicalCPUs()
{
#if defined(AVS_WINDOWS)
#ifdef MSVC
  typedef BOOL(WINAPI* LPFN_GLPI)(PSYSTEM_LOGICAL_PROCESSOR_INFORMATION, PDWORD);
  LPFN_GLPI glpi;
  BOOL done = FALSE;
  PSYSTEM_LOGICAL_PROCESSOR_INFORMATION buffer = NULL;
  PSYSTEM_LOGICAL_PROCESSOR_INFORMATION ptr = NULL;
  DWORD returnLength = 0;
  [[maybe_unused]] DWORD logicalProcessorCount = 0;
  [[maybe_unused]] DWORD numaNodeCount = 0;
  [[maybe_unused]] DWORD processorCoreCount = 0;
  [[maybe_unused]] DWORD processorL1CacheCount = 0;
  [[maybe_unused]] DWORD processorL2CacheCount = 0;
  [[maybe_unused]] DWORD processorL3CacheCount = 0;
  [[maybe_unused]] DWORD processorPackageCount = 0;
  DWORD byteOffset = 0;
  PCACHE_DESCRIPTOR Cache;

  glpi = (LPFN_GLPI)GetProcAddress(
    GetModuleHandle(TEXT("kernel32")),
    "GetLogicalProcessorInformation");
  if (NULL == glpi)
  {
    //    _tprintf(TEXT("\nGetLogicalProcessorInformation is not supported.\n"));
    return (0);
  }

  while (!done)
  {
    BOOL rc = glpi(buffer, &returnLength);

    if (FALSE == rc)
    {
      if (GetLastError() == ERROR_INSUFFICIENT_BUFFER)
      {
        if (buffer)
          free(buffer);

        buffer = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION)malloc(
          returnLength);

        if (NULL == buffer)
        {
          //          _tprintf(TEXT("\nError: Allocation failure\n"));
          return (0);
        }
      }
      else
      {
        //        _tprintf(TEXT("\nError %d\n"), GetLastError());
        return (0);
      }
    }
    else
    {
      done = TRUE;
    }
  }

  ptr = buffer;

  while (byteOffset + sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION) <= returnLength)
  {
    switch (ptr->Relationship)
    {
    case RelationNumaNode:
      // Non-NUMA systems report a single record of this type.
      numaNodeCount++;
      break;

    case RelationProcessorCore:
      processorCoreCount++;

      // A hyperthreaded core supplies more than one logical processor.
      logicalProcessorCount += CountSetBits<ULONG_PTR>(ptr->ProcessorMask);
      break;

    case RelationCache:
      // Cache data is in ptr->Cache, one CACHE_DESCRIPTOR structure for each cache.
      Cache = &ptr->Cache;
      if (Cache->Level == 1)
      {
        processorL1CacheCount++;
      }
      else if (Cache->Level == 2)
      {
        processorL2CacheCount++;
      }
      else if (Cache->Level == 3)
      {
        processorL3CacheCount++;
      }
      break;

    case RelationProcessorPackage:
      // Logical processors share a physical package.
      processorPackageCount++;
      break;

    default:
      //      _tprintf(TEXT("\nError: Unsupported LOGICAL_PROCESSOR_RELATIONSHIP value.\n"));
      return (0);
    }
    byteOffset += sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
    ptr++;
  }

  /*
  _tprintf(TEXT("\nGetLogicalProcessorInformation results:\n"));
  _tprintf(TEXT("Number of NUMA nodes: %d\n"),
    numaNodeCount);
  _tprintf(TEXT("Number of physical processor packages: %d\n"),
    processorPackageCount);
  _tprintf(TEXT("Number of processor cores: %d\n"),
    processorCoreCount);
  _tprintf(TEXT("Number of logical processors: %d\n"),
    logicalProcessorCount);
  _tprintf(TEXT("Number of processor L1/L2/L3 caches: %d/%d/%d\n"),
    processorL1CacheCount,
    processorL2CacheCount,
    processorL3CacheCount);
  */

  free(buffer);

  return processorCoreCount;
#else
  return 4; // TODO: GCC on Windows?
#endif
#elif defined(AVS_LINUX)
  std::set<int> core_ids;
  for (auto& p : fs::directory_iterator("/sys/devices/system/cpu")) {
    if (!p.path().filename().string().rfind("cpu", 0)) {
      std::ifstream ifs(p.path() / "topology/core_id");
      int core_id;
      if (ifs) {
        ifs >> core_id;
        if (ifs)
          core_ids.insert(core_id);
      }
    }
  }
  return core_ids.size();
#elif defined(AVS_MACOS)
  int cpu_cnt = 0;
  size_t cpu_cnt_size = sizeof(cpu_cnt);
  return sysctlbyname("hw.physicalcpu", &cpu_cnt, &cpu_cnt_size, NULL, 0) ? 0 : cpu_cnt;
#else
  return 4; // AVS_BSD TODO
#endif
}

// '.' decimal point regardless of the process locale. A host program or a plugin may call
// setlocale(LC_ALL, "") (e.g. Qt and GTK do on Linux), which switches the whole process to the
// environment's locale, possibly with a decimal comma.
static std::string FormatString(const char* fmt, va_list args)
{
  return vsprintf_c(fmt, args);
}

void* VideoFrame::operator new(size_t size) {
  return ::operator new(size);
}

VideoFrame::VideoFrame(VideoFrameBuffer* _vfb, AVSMap* avsmap, int _offset, int _pitch, int _row_size, int _height, int _pixel_type)
  : refcount(0), vfb(_vfb), offset(_offset), pitch(_pitch), row_size(_row_size), height(_height),
  offsetU(_offset), offsetV(_offset), pitchUV(0), row_sizeUV(0), heightUV(0),  // PitchUV=0 so this doesn't take up additional space
  offsetA(0), pitchA(0), row_sizeA(0),
  properties(avsmap),
  pixel_type(_pixel_type)
{
  InterlockedIncrement(&vfb->refcount);
}

VideoFrame::VideoFrame(VideoFrameBuffer* _vfb, AVSMap* avsmap, int _offset, int _pitch, int _row_size, int _height,
  int _offsetU, int _offsetV, int _pitchUV, int _row_sizeUV, int _heightUV, int _pixel_type)
  : refcount(0), vfb(_vfb), offset(_offset), pitch(_pitch), row_size(_row_size), height(_height),
  offsetU(_offsetU), offsetV(_offsetV), pitchUV(_pitchUV), row_sizeUV(_row_sizeUV), heightUV(_heightUV),
  offsetA(0), pitchA(0), row_sizeA(0),
  properties(avsmap),
  pixel_type(_pixel_type)
{
  InterlockedIncrement(&vfb->refcount);
}

VideoFrame::VideoFrame(VideoFrameBuffer* _vfb, AVSMap* avsmap, int _offset, int _pitch, int _row_size, int _height,
  int _offsetU, int _offsetV, int _pitchUV, int _row_sizeUV, int _heightUV, int _offsetA, int _pixel_type)
  : refcount(0), vfb(_vfb), offset(_offset), pitch(_pitch), row_size(_row_size), height(_height),
  offsetU(_offsetU), offsetV(_offsetV), pitchUV(_pitchUV), row_sizeUV(_row_sizeUV), heightUV(_heightUV),
  offsetA(_offsetA), pitchA(_pitch), row_sizeA(_row_size),
  properties(avsmap),
  pixel_type(_pixel_type)
{
  InterlockedIncrement(&vfb->refcount);
}
// Hack note: Use of Subframe will require an "InterlockedDecrement(&retval->refcount);" after
// assignment to a PVideoFrame, the same as for a "New VideoFrame" to keep the refcount consistant.
// P.F. ?? so far it works automatically

VideoFrame* VideoFrame::Subframe(int rel_offset, int new_pitch, int new_row_size, int new_height) const {
  // Change planar color formats to Y-only, which is quasi-interleaved
  int new_pixel_type;
  if (pixel_type & VideoInfo::CS_PLANAR)
    new_pixel_type = VideoInfo::CS_GENERIC_Y | (pixel_type & VideoInfo::CS_Sample_Bits_Mask);
  else
    new_pixel_type = pixel_type;

  return new VideoFrame(vfb, new AVSMap(), offset + rel_offset, new_pitch, new_row_size, new_height,
    new_pixel_type);
}

VideoFrame* VideoFrame::Subframe(int rel_offset, int new_pitch, int new_row_size, int new_height,
                                 int rel_offsetU, int rel_offsetV, int new_pitchUV) const {
  // Maintain plane size relationship
  const int new_row_sizeUV = !row_size ? 0 : MulDiv(new_row_size, row_sizeUV, row_size);
  const int new_heightUV   = !height   ? 0 : MulDiv(new_height,   heightUV,   height);

  // Remove alpha from color format
  int new_pixel_type;
  if (pixel_type & VideoInfo::CS_YUVA)
    new_pixel_type = (pixel_type & ~VideoInfo::CS_YUVA) | VideoInfo::CS_YUV;
  else if (pixel_type & VideoInfo::CS_RGBA_TYPE)
    new_pixel_type = (pixel_type & ~VideoInfo::CS_RGBA_TYPE) | VideoInfo::CS_RGB_TYPE;
  else
    new_pixel_type = pixel_type;

  return new VideoFrame(vfb, new AVSMap(), offset + rel_offset, new_pitch, new_row_size, new_height,
    rel_offsetU + offsetU, rel_offsetV + offsetV, new_pitchUV, new_row_sizeUV, new_heightUV,
    new_pixel_type);
}

// alpha support
VideoFrame* VideoFrame::Subframe(int rel_offset, int new_pitch, int new_row_size, int new_height,
                                 int rel_offsetU, int rel_offsetV, int new_pitchUV,
                                 int rel_offsetA) const {
  // Maintain plane size relationship
  const int new_row_sizeUV = !row_size ? 0 : MulDiv(new_row_size, row_sizeUV, row_size);
  const int new_heightUV   = !height   ? 0 : MulDiv(new_height,   heightUV,   height);

  return new VideoFrame(vfb, new AVSMap(), offset + rel_offset, new_pitch, new_row_size, new_height,
    offsetU + rel_offsetU, offsetV + rel_offsetV, new_pitchUV, new_row_sizeUV, new_heightUV,
    offsetA + rel_offsetA,
    pixel_type);
}

VideoFrameBuffer::VideoFrameBuffer() :
  data(nullptr),
  data_size(0),
  sequence_number(0),
  refcount(1),
  device(nullptr)
{ }


VideoFrameBuffer::VideoFrameBuffer(int size, int margin, Device* device) :
  data(device->Allocate(size, margin)),
  data_size(size),
  sequence_number(0),
  refcount(0),
  device(device)
{ }

VideoFrameBuffer::~VideoFrameBuffer() { DESTRUCTOR(); }
void VideoFrameBuffer::DESTRUCTOR() {
  //  _ASSERTE(refcount == 0);
  InterlockedIncrement(&sequence_number); // HACK: Notify any children with a pointer, this buffer has changed!!!
  if (data) device->Free(data);
  data = nullptr; // and mark it invalid!!
  data_size = 0;   // and don't forget to set the size to 0 as well!
  device = nullptr; // no longer related to a device
}


class AtExiter {
  struct AtExitRec {
    const IScriptEnvironment::ShutdownFunc func;
    void* const user_data;
    AtExitRec* const next;
    AtExitRec(IScriptEnvironment::ShutdownFunc _func, void* _user_data, AtExitRec* _next)
      : func(_func), user_data(_user_data), next(_next) {}
  };
  AtExitRec* atexit_list;

public:
  AtExiter() {
    atexit_list = 0;
  }

  void Add(IScriptEnvironment::ShutdownFunc f, void* d) {
    atexit_list = new AtExitRec(f, d, atexit_list);
  }

  void Execute(IScriptEnvironment* env) {
    while (atexit_list) {
      AtExitRec* next = atexit_list->next;
      atexit_list->func(atexit_list->user_data, env);
      delete atexit_list;
      atexit_list = next;
    }
  }
};


static std::string NormalizeString(const std::string& str)
{
  // lowercase
  std::string ret = str;
  for (size_t i = 0; i < ret.size(); ++i)
    ret[i] = asciiToLower(ret[i]);

  // trim trailing spaces
  size_t endpos = ret.find_last_not_of(" \t");
  if (std::string::npos != endpos)
    ret = ret.substr(0, endpos + 1);

  // trim leading spaces
  size_t startpos = ret.find_first_not_of(" \t");
  if (std::string::npos != startpos)
    ret = ret.substr(startpos);

  return ret;
}

typedef enum class _MtWeight
{
  MT_WEIGHT_0_DEFAULT,
  MT_WEIGHT_1_USERSPEC,
  MT_WEIGHT_2_USERFORCE,
  MT_WEIGHT_MAX
} MtWeight;

class ClipDataStore
{
public:

  // The clip instance that we hold data for.
  IClip* Clip = nullptr;

  // Clip was created directly by an Invoke() call
  bool CreatedByInvoke = false;

  ClipDataStore(IClip* clip) : Clip(clip) {};
};

class MtModeEvaluator
{
public:
  int NumChainedNice = 0;
  int NumChainedMulti = 0;
  int NumChainedSerial = 0;

  MtMode GetFinalMode(MtMode topInvokeMode)
  {
    if (NumChainedSerial > 0)
    {
      return MT_SERIALIZED;
    }
    else if (NumChainedMulti > 0)
    {
      if (MT_SERIALIZED == topInvokeMode)
      {
        return MT_SERIALIZED;
      }
      else
      {
        return MT_MULTI_INSTANCE;
      }
    }
    else
    {
      return topInvokeMode;
    }
  }

  void Accumulate(const MtModeEvaluator& other)
  {
    NumChainedNice += other.NumChainedNice;
    NumChainedMulti += other.NumChainedMulti;
    NumChainedSerial += other.NumChainedSerial;
  }

  void Accumulate(MtMode mode)
  {
    switch (mode)
    {
    case MT_NICE_FILTER:
      ++NumChainedNice;
      break;
    case MT_MULTI_INSTANCE:
      ++NumChainedMulti;
      break;
    case MT_SERIALIZED:
      ++NumChainedSerial;
      break;
    default:
      assert(0);
      break;
    }
  }

  static bool ClipSpecifiesMtMode(const PClip& clip)
  {
    int val = clip->SetCacheHints(CACHE_GET_MTMODE, 0);
    return (clip->GetVersion() >= 5) && (val > MT_INVALID) && (val < MT_MODE_COUNT);
  }

  static MtMode GetInstanceMode(const PClip& clip, MtMode defaultMode)
  {
    return ClipSpecifiesMtMode(clip) ? (MtMode)clip->SetCacheHints(CACHE_GET_MTMODE, 0) : defaultMode;
  }

  static MtMode GetInstanceMode(const PClip& clip)
  {
    return (MtMode)clip->SetCacheHints(CACHE_GET_MTMODE, 0);
  }

  static MtMode GetMtMode(const PClip& clip, const Function* invokeCall, const InternalEnvironment* env)
  {
    bool invokeModeForced;

    MtMode invokeMode = env->GetFilterMTMode(invokeCall, &invokeModeForced);
    if (invokeModeForced) {
      return invokeMode;
    }

    bool hasInstanceMode = ClipSpecifiesMtMode(clip);
    if (hasInstanceMode) {
      return GetInstanceMode(clip);
    }
    else {
      return invokeMode;
    }
  }

  static bool UsesDefaultMtMode(const PClip& clip, const Function* invokeCall, const InternalEnvironment* env)
  {
    return !ClipSpecifiesMtMode(clip) && !env->FilterHasMtMode(invokeCall);
  }

  void AddChainedFilter(const PClip& clip, MtMode defaultMode)
  {
    MtMode mode = GetInstanceMode(clip, defaultMode);
    Accumulate(mode);
  }
};


OneTimeLogTicket::OneTimeLogTicket(ELogTicketType type)
  : _type(type)
{}

OneTimeLogTicket::OneTimeLogTicket(ELogTicketType type, const Function* func)
  : _type(type), _function(func)
{}

OneTimeLogTicket::OneTimeLogTicket(ELogTicketType type, const std::string& str)
  : _type(type), _string(str)
{}

bool OneTimeLogTicket::operator==(const OneTimeLogTicket& other) const
{
  return (_type == other._type)
    && (_function == other._function)
    && (_string.compare(other._string) == 0);
}

namespace std
{
  template <>
  struct hash<OneTimeLogTicket>
  {
    std::size_t operator()(const OneTimeLogTicket& k) const
    {
      // TODO: This is a pretty poor combination function for hashes.
      // Find something better than a simple XOR.
      return hash<int>()(k._type)
        ^ hash<void*>()((void*)k._function)
        ^ hash<std::string>()((std::string)k._string);
    }
  };
}

#include "vartable.h"
#include "ThreadPool.h"
#include <map>
#include <unordered_set>
#include <atomic>
#include <stack>
#include "Prefetcher.h"
#include "BufferPool.h"
#include "ScriptEnvironmentTLS.h"

class ThreadScriptEnvironment;

// order is not important, unlike in IScriptEnvironment variants.
class ScriptEnvironment {
public:
  ScriptEnvironment();
  void CheckVersion(int version);
  int GetCPUFlags();
  int64_t GetCPUFlagsEx();
  void AddFunction(const char* name, const char* params, INeoEnv::ApplyFunc apply, void* user_data = 0);
  void AddFunction25(const char* name, const char* params, INeoEnv::ApplyFunc apply, void* user_data = 0);
  void AddFunctionPreV11C(const char* name, const char* params, INeoEnv::ApplyFunc apply, void* user_data = 0);
  bool FunctionExists(const char* name);
  PVideoFrame NewVideoFrameOnDevice(const VideoInfo& vi, int align, Device* device);
  PVideoFrame NewVideoFrameOnDevice(int row_size, int height, int align, int pixel_type, Device* device);
  PVideoFrame NewVideoFrame(const VideoInfo& vi, const PDevice& device);
  // variant #3, with frame property source
  PVideoFrame NewVideoFrameOnDevice(const VideoInfo& vi, int align, Device* device, const PVideoFrame *prop_src);
  // variant #1, with frame property source
  PVideoFrame NewVideoFrameOnDevice(int row_size, int height, int align, int pixel_type, Device* device, const PVideoFrame* prop_src);
  // variant #2, with frame property source
  PVideoFrame NewVideoFrame(const VideoInfo& vi, const PDevice& device, const PVideoFrame* prop_src);

  PVideoFrame NewPlanarVideoFrame(int row_size, int height, int row_sizeUV, int heightUV, int align, bool U_first, int pixel_type, Device* device);

  bool MakeWritable(PVideoFrame* pvf);
  void BitBlt(BYTE* dstp, int dst_pitch, const BYTE* srcp, int src_pitch, int row_size, int height);
  void AtExit(IScriptEnvironment::ShutdownFunc function, void* user_data);
  PVideoFrame Subframe(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height);
  int SetMemoryMax(int mem);
  int SetWorkingDir(const char* newdir);
  bool AcquireGlobalLock(const char* name);
  void ReleaseGlobalLock(const char* name);
  AVSC_CC ~ScriptEnvironment();
  void* ManageCache(int key, void* data);
  bool PlanarChromaAlignment(IScriptEnvironment::PlanarChromaAlignmentMode key);
  PVideoFrame SubframePlanar(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV);
  void DeleteScriptEnvironment();
  void ApplyMessage(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size, int textcolor, int halocolor, int bgcolor);
  void ApplyMessageEx(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size, int textcolor, int halocolor, int bgcolor, bool utf8);
  const AVS_Linkage* GetAVSLinkage();

  // alpha support
  PVideoFrame NewPlanarVideoFrame(int row_size, int height, int row_sizeUV, int heightUV, int align, bool U_first, bool alpha, int pixel_type, Device* device);
  PVideoFrame SubframePlanar(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV, int rel_offsetA);
  PVideoFrame SubframePlanarA(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV, int rel_offsetA);

  void copyFrameProps(const PVideoFrame& src, PVideoFrame& dst);
  const AVSMap* getFramePropsRO(const PVideoFrame& frame) AVS_NOEXCEPT;
  AVSMap* getFramePropsRW(PVideoFrame& frame) AVS_NOEXCEPT;
  int propNumKeys(const AVSMap* map) AVS_NOEXCEPT;
  const char* propGetKey(const AVSMap* map, int index) AVS_NOEXCEPT;
  int propNumElements(const AVSMap* map, const char* key) AVS_NOEXCEPT;
  char propGetType(const AVSMap* map, const char* key) AVS_NOEXCEPT;
  int propDeleteKey(AVSMap* map, const char* key) AVS_NOEXCEPT;
  int64_t propGetInt(const AVSMap* map, const char* key, int index, int* error); // not noexcept: a failed read with NULL error throws
  int propGetIntSaturated(const AVSMap* map, const char* key, int index, int* error) AVS_NOEXCEPT;
  double propGetFloat(const AVSMap* map, const char* key, int index, int* error); // not noexcept: a failed read with NULL error throws
  float propGetFloatSaturated(const AVSMap* map, const char* key, int index, int* error) AVS_NOEXCEPT;
  const char* propGetData(const AVSMap* map, const char* key, int index, int* error); // not noexcept: a failed read with NULL error throws
  int propGetDataSize(const AVSMap* map, const char* key, int index, int* error); // not noexcept: a failed read with NULL error throws
  int propGetDataTypeHint(const AVSMap* map, const char* key, int index, int* error); // not noexcept: a failed read with NULL error throws
  PClip propGetClip(const AVSMap* map, const char* key, int index, int* error); // not noexcept: a failed read with NULL error throws
  const PVideoFrame propGetFrame(const AVSMap* map, const char* key, int index, int* error); // not noexcept: a failed read with NULL error throws
  int propSetInt(AVSMap* map, const char* key, int64_t i, int append) AVS_NOEXCEPT;
  int propSetFloat(AVSMap* map, const char* key, double d, int append) AVS_NOEXCEPT;
  int propSetData(AVSMap* map, const char* key, const char* d, int length, int append) AVS_NOEXCEPT;
  int propSetDataH(AVSMap* map, const char* key, const char* d, int length, int type, int append) AVS_NOEXCEPT;
  int propSetClip(AVSMap* map, const char* key, PClip& clip, int append) AVS_NOEXCEPT;
  int propSetFrame(AVSMap* map, const char* key, const PVideoFrame& frame, int append) AVS_NOEXCEPT;

  const int64_t* propGetIntArray(const AVSMap* map, const char* key, int* error); // not noexcept: a failed read with NULL error throws
  const double* propGetFloatArray(const AVSMap* map, const char* key, int* error); // not noexcept: a failed read with NULL error throws
  int propSetIntArray(AVSMap* map, const char* key, const int64_t* i, int size) AVS_NOEXCEPT;
  int propSetFloatArray(AVSMap* map, const char* key, const double* d, int size) AVS_NOEXCEPT;

  AVSMap* createMap() AVS_NOEXCEPT;
  void freeMap(AVSMap* map) AVS_NOEXCEPT;
  void clearMap(AVSMap* map) AVS_NOEXCEPT;
  
  PVideoFrame NewVideoFrame(const VideoInfo& vi, const PVideoFrame* prop_src, int align = FRAME_ALIGN);

  bool MakePropertyWritable(PVideoFrame* pvf); // V9

  /* IScriptEnvironment2 */
  bool LoadPlugin(const char* filePath, bool throwOnError, AVSValue *result);
  void AddAutoloadDir(const char* dirPath, bool toFront);
  void ClearAutoloadDirs();
  void AutoloadPlugins();
  void AddFunction(const char* name, const char* params, INeoEnv::ApplyFunc apply, void* user_data, const char *exportVar);
  bool InternalFunctionExists(const char* name);
  bool PluginFunctionExists(const char* name); // loaded plugin or script function, no autoload
  void AdjustMemoryConsumption(size_t amount, bool minus);
  void SetFilterMTMode(const char* filter, MtMode mode, bool force);
  void SetFilterMTMode(const char* filter, MtMode mode, MtWeight weight);
  void SetFilterProp(const char* filter, const char* key, const AVSValue& value, int mode);
  void SetFilterPropConditional(const char* filter, const char* param_name, const AVSValue& param_match,
                                const char* key, const AVSValue& value, int mode);
  const char* GetFilterProps();
  void SetFilterPropPassthrough(const char* filter);
  std::shared_ptr<const BitmapFont> GetCachedBitmapFont(int size, const char* name, bool bold);
  MtMode GetFilterMTMode(const Function* filter, bool* is_forced) const;
  void ParallelJob(ThreadWorkerFuncPtr jobFunc, void* jobData, IJobCompletion* completion);
  IJobCompletion* NewCompletion(size_t capacity);
  size_t  GetEnvProperty(AvsEnvProperty prop);
  ClipDataStore* ClipData(IClip* clip);
  MtMode GetDefaultMtMode() const;
  bool FilterHasMtMode(const Function* filter) const;
  void SetLogParams(const char* target, int level, bool utf8);
  void LogMsg(int level, const char* fmt, ...);
  void LogMsg_valist(int level, const char* fmt, va_list va);
  void LogMsgOnce(const OneTimeLogTicket& ticket, int level, const char* fmt, ...);
  void LogMsgOnce_valist(const OneTimeLogTicket& ticket, int level, const char* fmt, va_list va);

  void SetMaxCPU(const char *features); // fixme: why is here InternalEnvironment?

  /* INeoEnv */
  bool Invoke_(AVSValue *result, const AVSValue& implicit_last,
    const char* name, const Function *f, const AVSValue& args, const char* const* arg_names,
    InternalEnvironment* env_thread, bool is_runtime, int script_utf8 = InternalEnvironment::SCRIPT_UTF8_KEEP,
    bool* args_moved = nullptr);

  PDevice GetDevice(AvsDeviceType device_type, int device_index) const;
  int SetMemoryMax(AvsDeviceType type, int index, int mem);

  PVideoFrame GetOnDeviceFrame(const PVideoFrame& src, Device* device);
  void ParallelJob(ThreadWorkerFuncPtr jobFunc, void* jobData, IJobCompletion* completion, InternalEnvironment *env);
  ThreadPool* NewThreadPool(size_t nThreads);
  void SetGraphAnalysis(bool enable) { graphAnalysisEnable = enable; }

  char* ListAutoloadDirs();
  char* ListAutoloadedFunctions();

  void IncEnvCount() { InterlockedIncrement(&EnvCount); }
  void DecEnvCount() { InterlockedDecrement(&EnvCount); }

  ConcurrentVarStringFrame* GetTopFrame() { return &top_frame; }
  void SetCacheMode(CacheMode mode) { cacheMode = mode; }
  CacheMode GetCacheMode() { return cacheMode; }
  void SetDeviceOpt(DeviceOpt opt, int val);
  size_t GetInvokeStackSize() { return invoke_stack.size(); }

  void UpdateFunctionExports(const char* funcName, const char* funcParams, const char* exportVar);

  // public, AVSMap error should access
  void ThrowError(const char* fmt, ...);

  ThreadScriptEnvironment* GetMainThreadEnv() { return threadEnv.get(); }

  class VFBStorage : public VideoFrameBuffer {
  public:
    std::atomic<int64_t> last_freed_timestamp;
    int free_count;
    int margin;
    PGraphMemoryNode memory_node;

    // Helper to update VFB timestamp from external code
    static void UpdateVFBFreeTimestamp(VideoFrameBuffer* vfb) {
      static std::atomic<int64_t> global_free_counter{ 0 };
      static_cast<VFBStorage*>(vfb)->last_freed_timestamp = ++global_free_counter;
    }

    VFBStorage()
      : VideoFrameBuffer(),
      free_count(0),
      margin(0)
    {
    }

    VFBStorage(int size, int margin, Device* device)
      : VideoFrameBuffer(size, margin, device),
      free_count(0),
      margin(margin)
    {
    }

    void Attach(FilterGraphNode* node) {
      if (memory_node) {
        memory_node->OnFree(data_size, device);
        memory_node = nullptr;
      }
      if (node != nullptr) {
        memory_node = node->GetMemoryNode();
        memory_node->OnAllocate(data_size, device);
      }
    }

    ~VFBStorage() {
      if (memory_node) {
        memory_node->OnFree(data_size, device);
        memory_node = nullptr;
      }
#ifdef _DEBUG
      if (data && (device->device_type == DEV_TYPE_CPU)) {
        // check buffer overrun
        int* pInt = (int*)(data + margin + data_size);
        if (pInt[0] != 0xDEADBEEF ||
          pInt[1] != 0xDEADBEEF ||
          pInt[2] != 0xDEADBEEF ||
          pInt[3] != 0xDEADBEEF)
        {
          printf("Buffer overrun!!!\n");
        }
      }
#endif
    }
  };

private:
  typedef IScriptEnvironment::NotFound NotFound;
  typedef IScriptEnvironment::ApplyFunc ApplyFunc;

  // Tritical May 2005
  // Note order here!!
  // AtExiter has functions which
  // rely on StringDump elements.
  ConcurrentVarStringFrame top_frame;
  std::unique_ptr<ThreadScriptEnvironment> threadEnv;
  std::mutex string_mutex;

  AtExiter at_exit;
  ThreadPool* thread_pool;

  PluginManager* plugin_manager;
  std::recursive_mutex plugin_mutex;

  long EnvCount; // for ThreadScriptEnvironment leak detection

  void VThrowError(const char* fmt, va_list va);

  const Function* Lookup(const char* search_name, const AVSValue* args, size_t num_args,
    bool &pstrict, size_t args_names_count, const char* const* arg_names, IScriptEnvironment2* env_thread);
  bool CheckArguments(const Function* f, const AVSValue* args, size_t num_args,
    bool &pstrict, size_t args_names_count, const char* const* arg_names);
  std::unordered_map<IClip*, ClipDataStore> clip_data;

  void ExportBuiltinFilters();

  bool PlanarChromaAlignmentState;

  long hrfromcoinit;
  uint32_t coinitThreadId;

  struct DebugTimestampedFrame
  {
    VideoFrame* frame;

#ifdef _DEBUG
    std::chrono::time_point<std::chrono::high_resolution_clock> timestamp;
#endif

    DebugTimestampedFrame(VideoFrame* _frame)
      : frame(_frame)
#ifdef _DEBUG
      , timestamp(std::chrono::high_resolution_clock::now())
#endif
    {}
  };

  typedef std::vector<DebugTimestampedFrame> VideoFrameArrayType;
  typedef std::map<VideoFrameBuffer *, VideoFrameArrayType> FrameBufferRegistryType;
  typedef std::map<size_t, FrameBufferRegistryType> FrameRegistryType2; // post r1825 P.F.
  typedef mapped_list<AvsCache*> CacheRegistryType;


  FrameRegistryType2 FrameRegistry2; // P.F.
#ifdef _DEBUG
  void ListFrameRegistry(size_t min_size, size_t max_size, bool someframes);
#endif

  std::unique_ptr<DeviceManager> Devices;
  CacheRegistryType CacheRegistry; // every cache, least recently used first
  AvsCache* FrontCache; // the cache registered last (Invoke names it); also in CacheRegistry
  VideoFrame* GetNewFrame(size_t vfb_size, size_t margin, Device* device);
  VideoFrame* GetFrameFromRegistry(size_t vfb_size, Device* device);
  void RegisterSubFrameInRegistry(size_t vfb_size, VideoFrameBuffer* vfb, VideoFrame* new_frame);
  int ShrinkCache(Device* device, size_t request);
  void FreeUnusedFrameBuffers(Device* device);
  VideoFrame* AllocateFrame(size_t vfb_size, size_t margin, Device* device);
  std::recursive_mutex memory_mutex;
  std::recursive_mutex invoke_mutex; // 3.7.2
  // 3.7.2: 
  // Distinct invoke mutex from memory_mutex because a background GetFrame and Invoke would deadlock
  // when called specially by AvsPMod: Eval, then the resulting clip variable is ConvertToRGB32'd
  // by using Invoke.
  // 
  // GetFrame can require accessing FrameRegistry (NewVideoFrame).
  // When an Clip is obtained from Eval which script has e.g. Prefetch(2) at the end then it runs 
  // worker threads in the background, doing GetFrame calls.
  // When this AVS Clip is further ConvertToYUV444'd (using Invoke) it calles GetFrame(0) in its
  // constructor for getting frame properties and prepare the filter upon them. (this is not a real
  // frame property but rather a clip property which is the same for all frames, we are using frame#0 for
  // frame property source.
  // 
  // Two things are running parallel: 
  // - a GetFrame from Invoke which holds a memory_mutex, then locks a MT_SERIALIZED mutex.
  // - a GetFrame from the prefetcher of the already Eval'd Clip which first holds a
  //   MT_SERIALIZED mutex then may lock a memory_mutex.
  // Finally they deadlock on the source filter's ChildFilter MT guard (MtGuard::GetFrame, MT_SERIALIZED).
  // Serialized access from prefetch 
  // - gets a ChildFilter mutex, calls GetFrame which would require memory_mutex (NewVideoFrame).
  // Serialized access from Invoke 
  // - _Invoke locks the memory_mutex, then would obtain ChildFilter mutex.
  // 
  // Under specific timing conditions which surely happens in tenth of seconds we get deadlock.
  //
  // Solution: a new invoke_mutex is introduced besides memory_mutex.
  // Other sub-tasks are already guarded with other mutexes: e.g. plugin_mutex, string_mutex.
  // Note: An earlier attempt to avoid this problem was introducing
  //   int ScriptEnvironment::suppressThreadCount; (GetSuppressThreadCount)
  //   "Concurrent GetFrame with Invoke causes deadlock.
  //   Increment this variable when Invoke running
  //   to prevent submitting job to threadpool"
  // But this cannot handle the above mentioned case, because by that time threadpool is already working.

  int frame_align;
  int plane_align;

  //BufferPool BufferPool;

  typedef std::vector<MTGuard*> MTGuardRegistryType;
  MTGuardRegistryType MTGuardRegistry;

  std::vector <std::unique_ptr<ThreadPool>> ThreadPoolRegistry;
  size_t nTotalThreads;
  size_t nMaxFilterInstances;

  // Members used to reconstruct Association between Invoke() calls and filter instances
  std::stack<MtModeEvaluator*> invoke_stack;

  // MT mode specifications
  std::unordered_map<std::string, std::pair<MtMode, MtWeight>> MtMap;
  MtMode DefaultMtMode = MtMode::MT_MULTI_INSTANCE;
  static const std::string DEFAULT_MODE_SPECIFIER;

  // Auto filter-property injection
  struct PropEntry {
    std::string key;         // frame property key to inject
    AVSValue value;          // int, float, string, function, or undefined (capture from named arg)
    int mode;                // AVSPropAppendMode
    std::string param_name;  // if non-empty: only inject when named call arg 'param_name' == param_match
    AVSValue param_match;    // the value to compare against (only used when param_name is non-empty)
  };
  std::unordered_map<std::string, std::vector<PropEntry>> FilterPropMap;

  // Bitmap font cache: fonts are immutable after creation and shared by all filters of this environment.
  // Key: name (or BDF file name), size, bold.
  // Optional:
  // A font loaded from a BDF file is loaded again when the file's modification time changed.
  struct FontCacheEntry {
    std::shared_ptr<const BitmapFont> font;
    bool from_file;
    fs::file_time_type file_time; // valid when from_file
  };
  std::unordered_map<std::string, FontCacheEntry> font_cache;
  std::mutex font_cache_mutex;
  std::unordered_set<std::string> FilterPropPassthroughSet; // filters that need input-prop forwarding

  // Logging-related members
  int LogLevel;
  std::string LogTarget;
  std::ofstream LogFileStream;
  std::unordered_set<OneTimeLogTicket> LogTickets;

  // filter graph
  bool graphAnalysisEnable;

  typedef std::vector<FilterGraphNode*> GraphNodeRegistryType;
  GraphNodeRegistryType GraphNodeRegistry;

  CacheMode cacheMode;

  int64_t cpuFlagsEx; // extended 64 bits CPU flags
  size_t cache_size_L2;

  void InitMT();
};

namespace VFBHelper {
  int GetMargin(const VideoFrameBuffer* vfb) {
    // Used for the debug overrun guard calculation.
    // (vfb's are always ScriptEnvironment::VFBStorage in real).
    return static_cast<const ScriptEnvironment::VFBStorage*>(vfb)->margin;
  }
}

#ifdef ALTERNATIVE_VFB_TIMESTAMP
// wrapper for VideoFrameBuffer destroy
namespace VFBHelper {
  void UpdateVFBFreeTimestamp(VideoFrameBuffer* vfb) {
    ScriptEnvironment::VFBStorage::UpdateVFBFreeTimestamp(vfb);
  }
}
#endif

const std::string ScriptEnvironment::DEFAULT_MODE_SPECIFIER = "DEFAULT_MT_MODE";

// Only ThrowError and Sprintf is implemented(Used by destructor)
class MinimumScriptEnvironment : public IScriptEnvironment {
  VarTable var_table;
public:
  MinimumScriptEnvironment(ConcurrentVarStringFrame* top_frame) : var_table(top_frame) { }
  virtual ~MinimumScriptEnvironment() {}
  virtual int __stdcall GetCPUFlags() {
    throw AvisynthError("Not Implemented");
  }
  virtual char* __stdcall SaveString(const char* s, int length = -1) {
    return var_table.SaveString(s, length);
  }
  virtual char* Sprintf(const char* fmt, ...) {
    va_list val;
    va_start(val, fmt);
    char* result = VSprintf(fmt, val);
    va_end(val);
    return result;
  }
  virtual char* __stdcall VSprintf(const char* fmt, va_list val) {
    try {
      std::string str = FormatString(fmt, val);
      return var_table.SaveString(str.c_str(), int(str.size())); // SaveString will add the NULL in len mode.
    }
    catch (...) {
      return NULL;
    }
  }
  __declspec(noreturn) virtual void ThrowError(const char* fmt, ...) {
    va_list val;
    va_start(val, fmt);
    VThrowError(fmt, val);
    va_end(val);
    // Compiler doesn't recognize that the function would not return.
    // With this line we are satisfying the noreturn attribute.
    // Anyway, this is unreachable code.
    std::terminate();
  }
  void __stdcall VThrowError(const char* fmt, va_list va)
  {
    std::string msg;
    try {
      msg = FormatString(fmt, va);
    }
    catch (...) {
      msg = "Exception while processing ScriptEnvironment::ThrowError().";
    }
    // Throw...
    throw AvisynthError(var_table.SaveString(msg.c_str()));
  }
  virtual void __stdcall AddFunction(const char* name, const char* params, ApplyFunc apply, void* user_data) {
    throw AvisynthError("Not Implemented");
  }
  virtual bool __stdcall FunctionExists(const char* name) {
    throw AvisynthError("Not Implemented");
  }
  virtual AVSValue __stdcall Invoke(const char* name, const AVSValue args, const char* const* arg_names = 0) {
    throw AvisynthError("Not Implemented");
  }
  virtual AVSValue __stdcall GetVar(const char* name) {
    throw AvisynthError("Not Implemented");
  }
  virtual bool __stdcall SetVar(const char* name, const AVSValue& val) {
    throw AvisynthError("Not Implemented");
  }
  virtual bool __stdcall SetGlobalVar(const char* name, const AVSValue& val) {
    throw AvisynthError("Not Implemented");
  }
  virtual void __stdcall PushContext(int level = 0) {
    throw AvisynthError("Not Implemented");
  }
  virtual void __stdcall PopContext() {
    throw AvisynthError("Not Implemented");
  }
  virtual PVideoFrame __stdcall NewVideoFrame(const VideoInfo& vi, int align = FRAME_ALIGN) {
    throw AvisynthError("Not Implemented");
  }
  virtual bool __stdcall MakeWritable(PVideoFrame* pvf) {
    throw AvisynthError("Not Implemented");
  }
  virtual void __stdcall BitBlt(BYTE* dstp, int dst_pitch, const BYTE* srcp, int src_pitch, int row_size, int height) {
    throw AvisynthError("Not Implemented");
  }
  virtual void __stdcall AtExit(ShutdownFunc function, void* user_data) {
    throw AvisynthError("Not Implemented");
  }
  virtual void __stdcall CheckVersion(int version = AVISYNTH_INTERFACE_VERSION) {
    throw AvisynthError("Not Implemented");
  }
  virtual PVideoFrame __stdcall Subframe(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height) {
    throw AvisynthError("Not Implemented");
  }
  virtual int __stdcall SetMemoryMax(int mem) {
    throw AvisynthError("Not Implemented");
  }
  virtual int __stdcall SetWorkingDir(const char * newdir) {
    throw AvisynthError("Not Implemented");
  }
  virtual void* __stdcall ManageCache(int key, void* data) {
    throw AvisynthError("Not Implemented");
  }
  virtual bool __stdcall PlanarChromaAlignment(PlanarChromaAlignmentMode key) {
    throw AvisynthError("Not Implemented");
  }
  virtual PVideoFrame __stdcall SubframePlanar(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size,
    int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV) {
    throw AvisynthError("Not Implemented");
  }
  virtual void __stdcall DeleteScriptEnvironment() {
    throw AvisynthError("Not Implemented");
  }
  virtual void __stdcall ApplyMessage(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size,
    int textcolor, int halocolor, int bgcolor) {
    throw AvisynthError("Not Implemented");
  }
  virtual const AVS_Linkage* __stdcall GetAVSLinkage() {
    throw AvisynthError("Not Implemented");
  }
  virtual AVSValue __stdcall GetVarDef(const char* name, const AVSValue& def = AVSValue()) {
    throw AvisynthError("Not Implemented");
  }
};

/* ---------------------------------------------------------------------------------
*  Interface transformation hack
* ---------------------------------------------------------------------------------
*/
InternalEnvironment* GetAndRevealCamouflagedEnv(IScriptEnvironment* env) {
  InternalEnvironment* IEnv;

  // This function is called from CacheGuard::GetFrame/GetAudio, Prefetcher::GetFrame/GetAudio,
  // ScriptClip::GetFrame, ConditionalFilter::GetFrame, and other runtime filters.
  // When GetFrame is called from an AviSynth C++ 2.5 or PreV11C plugin constructor (xx_Create),
  // or such a plugin is inside a runtime function, then
  // 'env' is a disguised IScriptEnvironment_Avs25/AvsPreV11C, which we cannot
  // static_cast to InternalEnvironment directly.
  // We need to determine whether the environment is v2.5/PreV11C and act accordingly.

  if (env->ManageCache((int)MC_QueryAvs25, nullptr) == (intptr_t*)1) {
    IEnv = static_cast<InternalEnvironment*>(reinterpret_cast<IScriptEnvironment_Avs25*>(env));
  }
  else if (env->ManageCache((int)MC_QueryAvsPreV11C, nullptr) == (intptr_t*)1) {
    IEnv = static_cast<InternalEnvironment*>(reinterpret_cast<IScriptEnvironment_AvsPreV11C*>(env));
  }
  else {
    IEnv = static_cast<InternalEnvironment*>(env);
  }
  return IEnv;
}

/* ---------------------------------------------------------------------------------
*  Per thread data
* ---------------------------------------------------------------------------------
*/
struct ScriptEnvironmentTLS
{
  const int thread_id;
  // PF 161223 why do we need thread-local global variables?
  // comment remains here until it gets cleared, anyway, I make it of no use
  VarTable var_table;
  BufferPool buffer_pool;
  Device* currentDevice;
  bool closing;                 // Used to avoid deadlock, if vartable is being accessed while shutting down (Popcontext)
  int ImportDepth;
  // GetFrame and Invoke depth, cache growth suppression and the UTF-8 script flag are kept per OS thread,
  // see ThreadCallState.h

  FilterGraphNode* currentGraphNode;
  volatile long refcount;

  ScriptEnvironmentTLS(int thread_id, InternalEnvironment* core)
    : thread_id(thread_id)
    , var_table(core->GetTopFrame())
    , buffer_pool(core)
    , currentDevice(NULL)
    , closing(false)
    , ImportDepth(0)
    , currentGraphNode(nullptr)
    , refcount(1)
  {
  }
};

// per thread data is bound to a thread (not ThreadScriptEnvironment)
// since some filter (e.g. svpflow1) ignores env given for GetFrame, and always use main thread's env.
// this is a work-around for that.
#if defined(AVS_WINDOWS) && !defined(__GNUC__)
#  ifdef XP_TLS
extern DWORD dwTlsIndex;
#  else
// does not work on XP when DLL is dynamic loaded. see dwTlsIndex instead
__declspec(thread) ScriptEnvironmentTLS* g_TLS = nullptr;
#  endif
#else
__thread ScriptEnvironmentTLS* g_TLS = nullptr;
#endif

// per OS thread call stack state, see ThreadCallState.h; stored like g_TLS
#if defined(AVS_WINDOWS) && !defined(__GNUC__) && defined(XP_TLS)
// the value itself in the TLS slot (main.cpp allocates the indexes)
extern DWORD dwTlsIndexFrameDepth, dwTlsIndexInvokeDepth, dwTlsIndexSuppressCaching, dwTlsIndexScriptUtf8;
#  define CALLSTATE_GET(type, name) ((type)(intptr_t)TlsGetValue(dwTlsIndex##name))
#  define CALLSTATE_SET(name, value) TlsSetValue(dwTlsIndex##name, (LPVOID)(intptr_t)(value))
#else
#  if defined(AVS_WINDOWS) && !defined(__GNUC__)
#    define CALLSTATE_THREAD __declspec(thread)
#  else
#    define CALLSTATE_THREAD __thread
#  endif
static CALLSTATE_THREAD int g_FrameDepth = 0;
static CALLSTATE_THREAD int g_InvokeDepth = 0;
static CALLSTATE_THREAD bool g_SuppressCaching = false;
static CALLSTATE_THREAD bool g_ScriptUtf8 = false;
#  define CALLSTATE_GET(type, name) (g_##name)
#  define CALLSTATE_SET(name, value) (g_##name = (value))
#endif
int ThreadCallState::FrameDepth() { return CALLSTATE_GET(int, FrameDepth); }
void ThreadCallState::SetFrameDepth(int depth) { CALLSTATE_SET(FrameDepth, depth); }
int ThreadCallState::InvokeDepth() { return CALLSTATE_GET(int, InvokeDepth); }
void ThreadCallState::SetInvokeDepth(int depth) { CALLSTATE_SET(InvokeDepth, depth); }
bool ThreadCallState::SuppressCaching() { return CALLSTATE_GET(bool, SuppressCaching); }
void ThreadCallState::SetSuppressCaching(bool on) { CALLSTATE_SET(SuppressCaching, on); }
bool ThreadCallState::ScriptUtf8() { return CALLSTATE_GET(bool, ScriptUtf8); }
void ThreadCallState::SetScriptUtf8(bool on) { CALLSTATE_SET(ScriptUtf8, on); }
#undef CALLSTATE_GET
#undef CALLSTATE_SET

class ThreadScriptEnvironment : public InternalEnvironment
{
  ScriptEnvironment* core;
  ScriptEnvironmentTLS* coreTLS;
  ScriptEnvironmentTLS myTLS;
public:

  ThreadScriptEnvironment(int thread_id, ScriptEnvironment* core, ScriptEnvironmentTLS* coreTLS)
    : core(core)
    , coreTLS(coreTLS)
    , myTLS(thread_id, this)
  {
    if (coreTLS == nullptr) {
      // when this is main thread TLS
      this->coreTLS = &myTLS;
    }
    if (thread_id != 0) {
      // thread pool thread
#ifdef XP_TLS
      ScriptEnvironmentTLS* g_TLS = (ScriptEnvironmentTLS*)(TlsGetValue(dwTlsIndex));
#endif
      if (g_TLS != nullptr) {
        ThrowError("Detected multiple ScriptEnvironmentTLSs for a single thread");
      }
      g_TLS = &myTLS;
#ifdef XP_TLS
      if (!TlsSetValue(dwTlsIndex, g_TLS)) {
        ThrowError("Could not store thread local value for ScriptEnvironmentTLS");
      }
#endif
    }
    core->IncEnvCount(); // for leak detection
  }

  ~ThreadScriptEnvironment() {
    core->DecEnvCount(); // for leak detection
  }

  ScriptEnvironmentTLS* GetTLS() { return &myTLS; }

#ifdef XP_TLS
  // a ? : b, evaluate 'a' only once
#define IFNULL(a, b) ([&](){ auto val = (a); return ((val) == nullptr ? (b) : (val)); }())
#define DISPATCH(name) IFNULL((ScriptEnvironmentTLS*)(TlsGetValue(dwTlsIndex)), coreTLS)->name
#else
#define DISPATCH(name) (g_TLS ? g_TLS : coreTLS)->name
#endif


  AVSValue __stdcall GetVar(const char* name)
  {
    if (DISPATCH(closing)) return AVSValue();  // We easily risk  being inside the critical section below, while deleting variables.
    AVSValue val;
    if (DISPATCH(var_table).Get(name, &val))
      return val;
    else
      throw IScriptEnvironment::NotFound();
  }

  bool __stdcall SetVar(const char* name, const AVSValue& val)
  {
    if (DISPATCH(closing)) return true;  // We easily risk  being inside the critical section below, while deleting variables.
    return DISPATCH(var_table).Set(name, val);
  }

  bool __stdcall SetGlobalVar(const char* name, const AVSValue& val)
  {
    if (DISPATCH(closing)) return true;  // We easily risk  being inside the critical section below, while deleting variables.
    return DISPATCH(var_table).SetGlobal(name, val);
  }

  void __stdcall PushContext(int level = 0)
  {
    DISPATCH(var_table).Push();
  }

  void __stdcall PopContext()
  {
    DISPATCH(var_table).Pop();
  }

  void __stdcall PushContextGlobal()
  {
    DISPATCH(var_table).PushGlobal();
  }

  void __stdcall PopContextGlobal()
  {
    DISPATCH(var_table).PopGlobal();
  }

  bool __stdcall GetVarTry(const char* name, AVSValue* val) const
  {
    if (DISPATCH(closing)) return false;  // We easily risk  being inside the critical section below, while deleting variables.
    return DISPATCH(var_table).Get(name, val);
  }

  AVSValue __stdcall GetVarDef(const char* name, const AVSValue& def)
  {
    if (DISPATCH(closing)) return def;  // We easily risk  being inside the critical section below, while deleting variables.
    AVSValue val;
    if (this->GetVarTry(name, &val))
      return val;
    else
      return def;
  }

  // GetVar variants of the 2.5 and pre-V11 C interfaces. These plugins don't know
  // 'l'ong and 'd'ouble: a variable holding one is returned as 'i'nt and 'f'loat,
  // like an Invoke25/InvokePreV11C result. The value is our own copy, converted in place.
  // 2.5: top level only, like Invoke25. PreV11C: array elements at any depth.
  AVSValue __stdcall GetVar25(const char* name)
  {
    AVSValue val = GetVar(name);
    ValueToCompat32bitNoLargeArrays(val, false);
    return val;
  }

  AVSValue __stdcall GetVarDef25(const char* name, const AVSValue& def)
  {
    AVSValue val = GetVarDef(name, def);
    ValueToCompat32bitNoLargeArrays(val, false);
    return val;
  }

  AVSValue __stdcall GetVarPreV11C(const char* name)
  {
    AVSValue val = GetVar(name);
    ValueToCompat32bitNoLargeArrays(val, true);
    return val;
  }

  AVSValue __stdcall GetVarDefPreV11C(const char* name, const AVSValue& def)
  {
    AVSValue val = GetVarDef(name, def);
    ValueToCompat32bitNoLargeArrays(val, true);
    return val;
  }

  bool __stdcall GetVarTryPreV11C(const char* name, AVSValue* val) const
  {
    if (!GetVarTry(name, val))
      return false;
    ValueToCompat32bitNoLargeArrays(*val, true);
    return true;
  }

  bool __stdcall GetVarBool(const char* name, bool def) const
  {
    if (DISPATCH(closing)) return false;  // We easily risk  being inside the critical section below, while deleting variables.
    AVSValue val;
    if (this->GetVarTry(name, &val))
      return val.AsBool(def);
    else
      return def;
  }

  int __stdcall GetVarInt(const char* name, int def) const
  {
    if (DISPATCH(closing)) return def;  // We easily risk  being inside the critical section below, while deleting variables.
    AVSValue val;
    if (this->GetVarTry(name, &val))
      return val.AsInt(def);
    else
      return def;
  }

  double __stdcall GetVarDouble(const char* name, double def) const
  {
    if (DISPATCH(closing)) return def;  // We easily risk  being inside the critical section below, while deleting variables.
    AVSValue val;
    if (this->GetVarTry(name, &val))
      return val.AsDblDef(def);
    else
      return def;
  }

  const char* __stdcall GetVarString(const char* name, const char* def) const
  {
    if (DISPATCH(closing)) return def;  // We easily risk  being inside the critical section below, while deleting variables.
    AVSValue val;
    if (this->GetVarTry(name, &val))
      return val.AsString(def);
    else
      return def;
  }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4244) // conversion from __int64, possible loss of data
#endif
  int64_t __stdcall GetVarLong(const char* name, int64_t def) const
  {
    if (DISPATCH(closing)) return def;  // We easily risk  being inside the critical section below, while deleting variables.
    AVSValue val;
    if (this->GetVarTry(name, &val))
      return val.AsLong(def); // v11: real int64 support
    else
      return def;
  }
#ifdef _MSC_VER
#pragma warning(pop)
#endif

  void* __stdcall Allocate(size_t nBytes, size_t alignment, AvsAllocType type)
  {
    if ((type != AVS_NORMAL_ALLOC) && (type != AVS_POOLED_ALLOC))
      return NULL;
    return DISPATCH(buffer_pool).Allocate(nBytes, alignment, type == AVS_POOLED_ALLOC);
  }

  void __stdcall Free(void* ptr)
  {
    DISPATCH(buffer_pool).Free(ptr);
  }

  Device* __stdcall GetCurrentDevice() const
  {
    return DISPATCH(currentDevice);
  }

  Device* __stdcall SetCurrentDevice(Device* device)
  {
    Device* old = DISPATCH(currentDevice);
    DISPATCH(currentDevice) = device;
    return old;
  }

  PVideoFrame __stdcall NewVideoFrame(const VideoInfo& vi, int align)
  {
    return core->NewVideoFrameOnDevice(vi, align, DISPATCH(currentDevice));
  }

  PVideoFrame __stdcall NewVideoFrameP(const VideoInfo& vi, const PVideoFrame *prop_src, int align)
  {
    return core->NewVideoFrameOnDevice(vi, align, DISPATCH(currentDevice), prop_src);
  }
    
  void* __stdcall GetDeviceStream()
  {
    return DISPATCH(currentDevice)->GetComputeStream();
  }

  void __stdcall DeviceAddCallback(void(*cb)(void*), void* user_data)
  {
    DeviceCompleteCallbackData cbdata = { cb, user_data };
    DISPATCH(currentDevice)->AddCompleteCallback(cbdata);
  }

  PVideoFrame __stdcall GetFrame(PClip c, int n, const PDevice& device)
  {
    DeviceSetter setter(this, (Device*)(void*)device);
    return c->GetFrame(n, this);
  }


  /* ---------------------------------------------------------------------------------
  *             S T U B S
  * ---------------------------------------------------------------------------------
  */

  bool __stdcall InternalFunctionExists(const char* name)
  {
    return core->InternalFunctionExists(name);
  }

  void __stdcall AdjustMemoryConsumption(size_t amount, bool minus)
  {
    core->AdjustMemoryConsumption(amount, minus);
  }

  void __stdcall CheckVersion(int version)
  {
    core->CheckVersion(version);
  }

  int __stdcall GetCPUFlags()
  {
    return core->GetCPUFlags();
  }

  int64_t __stdcall GetCPUFlagsEx()
  {
    return core->GetCPUFlagsEx();
  }

  char* __stdcall SaveString(const char* s, int length = -1)
  {
    return DISPATCH(var_table).SaveString(s, length);
  }

  char* __stdcall SaveString(const char* s, int length, bool escape)
  {
    return DISPATCH(var_table).SaveString(s, length, escape);
  }

  char* Sprintf(const char* fmt, ...)
  {
    va_list val;
    va_start(val, fmt);
    // do not call core->Sprintf, because cannot pass ... further
    char* result = VSprintf(fmt, val);
    va_end(val);
    return result;
  }

  char* __stdcall VSprintf(const char* fmt, va_list val)
  {
    try {
      std::string str = FormatString(fmt, val);
      return DISPATCH(var_table).SaveString(str.c_str(), int(str.size())); // SaveString will add the NULL in len mode.
    }
    catch (...) {
      return NULL;
    }
  }

  void ThrowError(const char* fmt, ...)
  {
    va_list val;
    va_start(val, fmt);
    VThrowError(fmt, val);
    va_end(val);
  }

  void __stdcall VThrowError(const char* fmt, va_list va)
  {
    std::string msg;
    try {
      msg = FormatString(fmt, va);
    }
    catch (...) {
      msg = "Exception while processing ScriptEnvironment::ThrowError().";
    }

    // Also log the error before throwing
    this->LogMsg(LOGLEVEL_ERROR, msg.c_str());

    // Throw...
    throw AvisynthError(DISPATCH(var_table).SaveString(msg.c_str()));
  }

  PVideoFrame __stdcall SubframePlanarA(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV, int rel_offsetA)
  {
    return core->SubframePlanarA(src, rel_offset, new_pitch, new_row_size, new_height, rel_offsetU, rel_offsetV, new_pitchUV, rel_offsetA);
  }

  bool __stdcall MakePropertyWritable(PVideoFrame* pvf)
  {
    return core->MakePropertyWritable(pvf);
  }

  void __stdcall copyFrameProps(const PVideoFrame& src, PVideoFrame& dst)
  {
    core->copyFrameProps(src, dst);
  }

  const AVSMap* __stdcall getFramePropsRO(const PVideoFrame& frame)
  {
    return core->getFramePropsRO(frame);
  }
  AVSMap* __stdcall getFramePropsRW(PVideoFrame& frame)
  {
    return core->getFramePropsRW(frame);
  }
  int __stdcall propNumKeys(const AVSMap* map)
  {
    return core->propNumKeys(map);
  }
  const char* __stdcall propGetKey(const AVSMap* map, int index)
  {
    return core->propGetKey(map, index);
  }
  int __stdcall propNumElements(const AVSMap* map, const char* key)
  {
    return core->propNumElements(map, key);
  }
  char __stdcall propGetType(const AVSMap* map, const char* key)
  {
    return core->propGetType(map, key);
  }
  int __stdcall propDeleteKey(AVSMap* map, const char* key)
  {
    return core->propDeleteKey(map, key);
  }
  int64_t __stdcall propGetInt(const AVSMap* map, const char* key, int index, int* error)
  {
    return core->propGetInt(map, key, index, error);
  }
  int __stdcall propGetIntSaturated(const AVSMap* map, const char* key, int index, int* error)
  {
    return core->propGetIntSaturated(map, key, index, error);
  }
  double __stdcall propGetFloat(const AVSMap* map, const char* key, int index, int* error)
  {
    return core->propGetFloat(map, key, index, error);
  }
  float __stdcall propGetFloatSaturated(const AVSMap* map, const char* key, int index, int* error)
  {
    return core->propGetFloatSaturated(map, key, index, error);
  }
  const char* __stdcall propGetData(const AVSMap* map, const char* key, int index, int* error)
  {
    return core->propGetData(map, key, index, error);
  }
  int __stdcall propGetDataSize(const AVSMap* map, const char* key, int index, int* error)
  {
    return core->propGetDataSize(map, key, index, error);
  }
  int __stdcall propGetDataTypeHint(const AVSMap* map, const char* key, int index, int* error)
  {
    return core->propGetDataTypeHint(map, key, index, error);
  }
  PClip __stdcall propGetClip(const AVSMap* map, const char* key, int index, int* error)
  {
    return core->propGetClip(map, key, index, error);
  }
  const PVideoFrame __stdcall propGetFrame(const AVSMap* map, const char* key, int index, int* error)
  {
    return core->propGetFrame(map, key, index, error);
  }
  int __stdcall propSetInt(AVSMap* map, const char* key, int64_t i, int append)
  {
    return core->propSetInt(map, key, i, append);
  }
  int __stdcall propSetFloat(AVSMap* map, const char* key, double d, int append)
  {
    return core->propSetFloat(map, key, d, append);
  }
  int __stdcall propSetData(AVSMap* map, const char* key, const char* d, int length, int append)
  {
    return core->propSetData(map, key, d, length, append);
  }
  int __stdcall propSetDataH(AVSMap* map, const char* key, const char* d, int length, int type, int append)
  {
    return core->propSetDataH(map, key, d, length, type, append);
  }
  int __stdcall propSetClip(AVSMap* map, const char* key, PClip& clip, int append)
  {
    return core->propSetClip(map, key, clip, append);
  }
  int __stdcall propSetFrame(AVSMap* map, const char* key, const PVideoFrame& frame, int append)
  {
    return core->propSetFrame(map, key, frame, append);
  }

  const int64_t* __stdcall propGetIntArray(const AVSMap* map, const char* key, int* error)
  {
    return core->propGetIntArray(map, key, error);
  }

  const double* __stdcall propGetFloatArray(const AVSMap* map, const char* key, int* error)
  {
    return core->propGetFloatArray(map, key, error);
  }

  int __stdcall propSetIntArray(AVSMap* map, const char* key, const int64_t* i, int size)
  {
    return core->propSetIntArray(map, key, i, size);
  }

  int __stdcall propSetFloatArray(AVSMap* map, const char* key, const double* d, int size)
  {
    return core->propSetFloatArray(map, key, d, size);
  }

  AVSMap* __stdcall createMap()
  {
    return core->createMap();
  }

  void __stdcall freeMap(AVSMap* map)
  {
    core->freeMap(map);
  }

  void __stdcall clearMap(AVSMap* map)
  {
    core->clearMap(map);
  }

  void __stdcall AddFunction(const char* name, const char* params, ApplyFunc apply, void* user_data = 0)
  {
    core->AddFunction(name, params, apply, user_data);
  }

  void __stdcall AddFunction25(const char* name, const char* params, ApplyFunc apply, void* user_data = 0)
  {
    core->AddFunction25(name, params, apply, user_data);
  }

  void __stdcall AddFunctionPreV11C(const char* name, const char* params, ApplyFunc apply, void* user_data = 0)
  {
    core->AddFunctionPreV11C(name, params, apply, user_data);
  }

  bool __stdcall FunctionExists(const char* name)
  {
    return core->FunctionExists(name);
  }

  bool IsRuntime() {
    // When invoked from GetFrame/GetAudio, skip all cache and mt mecanism
    bool is_runtime = true;

#ifdef XP_TLS
    ScriptEnvironmentTLS* g_TLS = (ScriptEnvironmentTLS*)(TlsGetValue(dwTlsIndex));
#endif
    if (g_TLS == nullptr) { // not called by thread
      if (GetFrameRecursiveCount() == 0) { // not called by GetFrame
        is_runtime = false;
      }
    }

    return is_runtime;
  }

  // thrower Invoke, IScriptEnvironment
  AVSValue __stdcall Invoke(const char* name,
    const AVSValue args, const char* const* arg_names)
  {
    AVSValue result;
    if (!core->Invoke_(&result, AVSValue(), name, nullptr, args, arg_names, this, IsRuntime()))
    {
      throw NotFound();
    }
    return result;
  }

  // thrower Invoke, IScriptEnvironment_Avs25
  AVSValue __stdcall Invoke25(const char* name,
    const AVSValue args, const char* const* arg_names)
  {
    AVSValue result;
    const bool success = core->Invoke_(&result, AVSValue(), name, nullptr, args, arg_names, this, IsRuntime());

    ((AVSValue*)&args)->MarkArrayAsNonDeepCopy();
    // In Avisynth+, arrays are deep-copied and freed. The 'args' array elements are freed upon Invoke25's exit.
    // But this call comes from a filter using Avisynth 2.5 header, where the caller would free the elements again, causing a crash.
    // We assume memory freeing is handled by the cpp 2.5 plugin.
    // If 'args' is an array, we convert its type to 'void' to prevent AVSValue destructor from freeing the array elements.
    // Unlike Avisynth+, the passed AVSValue is not a smart deep-copied array; it was allocated by the client and filled manually.

    if (!success)
      throw NotFound();

    // 2.5 plugins don't know about long and double types (top level, as GetVar25), nor arrays
    // of more than 32767 elements (an error)
    ValueToCompat32bitNoLargeArrays(result, false);

    return result;
  }

  // thrower Invoke, IScriptEnvironment_AvsPreV11C
  AVSValue __stdcall InvokePreV11C(const char* name,
    const AVSValue args, const char* const* arg_names)
  {
    AVSValue result;

    const bool success = core->Invoke_(&result, AVSValue(), name, nullptr, args, arg_names, this, IsRuntime());

    if (!success)
      throw NotFound();

    // PreV11C plugins don't know about 'l'ong and 'd'ouble basic types.
    // Convert them to 'i'nt and 'f'loat respectively.
    // A preV11C interface plugin (no avisynth_c_plugin_init2) can call avs_invoke
    // which would (if unchanged) result in a 64 bit type, like Pi() returns double.
    // Example call: 
    // AVS_Value ver = avs_invoke(Env, "Pi", avs_new_value_array(NULL, 0), NULL);
    // Array results are converted at any depth: one level e.g. propGetAsArray (frame properties
    // are flat, like VapourSynth maps), nested ones from script arrays (Eval("[[1.0/3]]")).
    // Only C callers get here (pre-V11 C plugin, or C host requesting a version below 11):
    // they reach the elements without an API call, the old avisynth_c.h inline avs_array_elt
    // reads v.d.array[index] directly.
    // Converted in place, result is our own deep copied value (see ValueToCompat32bitNoLargeArrays).
    ValueToCompat32bitNoLargeArrays(result, true);
    return result;
  }

  //  no-throw Invoke, IScriptEnvironment, Ex-IS2
  bool __stdcall InvokeTry(AVSValue* result,
    const char* name, const AVSValue& args, const char* const* arg_names)
  {
    return core->Invoke_(result, AVSValue(), name, nullptr, args, arg_names, this, IsRuntime());
  }

  // thrower Invoke + implicit last, since IS V8
  // created to have throw and non-throw (xxxxTry) versions from all Invokes
  AVSValue __stdcall Invoke2(const AVSValue& implicit_last,
    const char* name, const AVSValue args, const char* const* arg_names)
  {
    AVSValue result;
    if (!core->Invoke_(&result, implicit_last,
      name, nullptr, args, arg_names, this, IsRuntime()))
    {
      throw NotFound();
    }
    return result;
  }

  // no-throw Invoke + implicit last, Ex-INeo
  bool __stdcall Invoke2Try(AVSValue* result, const AVSValue& implicit_last,
    const char* name, const AVSValue args, const char* const* arg_names)
  {
    return core->Invoke_(result, implicit_last,
      name, nullptr, args, arg_names, this, IsRuntime());
  }

  // thrower Invoke + implicit last + PFunction
  AVSValue __stdcall Invoke3(const AVSValue& implicit_last,
    const PFunction& func, const AVSValue args, const char* const* arg_names)
  {
    AVSValue result;
    if (!core->Invoke_(&result, implicit_last,
      func->GetLegacyName(), func->GetDefinition(), args, arg_names, this, IsRuntime()))
    {
      throw NotFound();
    }
    return result;
  }

  // no-throw Invoke + implicit last + PFunction
  bool __stdcall Invoke3Try(AVSValue *result, const AVSValue& implicit_last,
    const PFunction& func, const AVSValue args, const char* const* arg_names)
  {
    return core->Invoke_(result, implicit_last,
      func->GetLegacyName(), func->GetDefinition(), args, arg_names, this, IsRuntime());
  }

  // King of all Invoke versions: no-throw Invoke + implicit last + funtion name + function definition
  bool __stdcall Invoke_(AVSValue *result, const AVSValue& implicit_last,
    const char* name, const Function *f, const AVSValue& args, const char* const* arg_names,
    int script_utf8, bool* args_moved)
  {
    return core->Invoke_(result, implicit_last, name, f, args, arg_names, this, IsRuntime(), script_utf8, args_moved);
  }

  bool __stdcall MakeWritable(PVideoFrame* pvf)
  {
    return core->MakeWritable(pvf);
  }

  void __stdcall BitBlt(BYTE* dstp, int dst_pitch, const BYTE* srcp, int src_pitch, int row_size, int height)
  {
    core->BitBlt(dstp, dst_pitch, srcp, src_pitch, row_size, height);
  }

  void __stdcall AtExit(IScriptEnvironment::ShutdownFunc function, void* user_data)
  {
    core->AtExit(function, user_data);
  }

  PVideoFrame __stdcall Subframe(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height)
  {
    return core->Subframe(src, rel_offset, new_pitch, new_row_size, new_height);
  }

  int __stdcall SetMemoryMax(int mem)
  {
    return core->SetMemoryMax(mem);
  }

  int __stdcall SetWorkingDir(const char* newdir)
  {
    return core->SetWorkingDir(newdir);
  }

  bool __stdcall AcquireGlobalLock(const char* name) {
    return core->AcquireGlobalLock(name);
  }

  void __stdcall ReleaseGlobalLock(const char* name) {
    core->ReleaseGlobalLock(name);
  }

  void* __stdcall ManageCache(int key, void* data)
  {
    if (
      (MANAGE_CACHE_KEYS)key == MC_QueryAvs25 ||
      (MANAGE_CACHE_KEYS)key == MC_QueryAvsPreV11C
      )
      return (intptr_t*)0;
    return core->ManageCache(key, data);
  }

  void* __stdcall ManageCache25(int key, void* data)
  {
    // We use a v2.5-special ManageCache call with special key to query if
    // env ptr is v2.5 even if casted to IScriptEnvironment 
    if ((MANAGE_CACHE_KEYS)key == MC_QueryAvs25)
      return (intptr_t *)1;
    return ManageCache(key, data);
  }

  void* __stdcall ManageCachePreV11C(int key, void* data)
  {
    // We use a preV11C-special ManageCache call with special key to query if
    // env ptr is preV11C even if casted to IScriptEnvironment 
    if ((MANAGE_CACHE_KEYS)key == MC_QueryAvsPreV11C)
      return (intptr_t*)1;
    return ManageCache(key, data);
  }

  bool __stdcall PlanarChromaAlignment(IScriptEnvironment::PlanarChromaAlignmentMode key)
  {
    return core->PlanarChromaAlignment(key);
  }

  PVideoFrame __stdcall SubframePlanar(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV)
  {
    return core->SubframePlanar(src, rel_offset, new_pitch, new_row_size, new_height, rel_offsetU, rel_offsetV, new_pitchUV);
  }

  void __stdcall DeleteScriptEnvironment()
  {
#ifdef XP_TLS
    ScriptEnvironmentTLS* g_TLS = (ScriptEnvironmentTLS*)(TlsGetValue(dwTlsIndex));
#endif
    if (g_TLS != nullptr) {
      ThrowError("Cannot delete environment from a TLS proxy.");
    }
    core->DeleteScriptEnvironment();
  }

  void __stdcall ApplyMessage(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size, int textcolor, int halocolor, int bgcolor)
  {
    core->ApplyMessage(frame, vi, message, size, textcolor, halocolor, bgcolor);
  }

  void __stdcall ApplyMessageEx(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size, int textcolor, int halocolor, int bgcolor, bool utf8)
  {
    core->ApplyMessageEx(frame, vi, message, size, textcolor, halocolor, bgcolor, utf8);
  }

  const AVS_Linkage* __stdcall GetAVSLinkage()
  {
    return core->GetAVSLinkage();
  }

  /* IScriptEnvironment2 */
  bool __stdcall LoadPlugin(const char* filePath, bool throwOnError, AVSValue* result)
  {
    return core->LoadPlugin(filePath, throwOnError, result);
  }

  void __stdcall AddAutoloadDir(const char* dirPath, bool toFront)
  {
    core->AddAutoloadDir(dirPath, toFront);
  }

  void __stdcall ClearAutoloadDirs()
  {
    core->ClearAutoloadDirs();
  }

  void __stdcall AutoloadPlugins()
  {
    core->AutoloadPlugins();
  }

  void __stdcall AddFunction(const char* name, const char* params, ApplyFunc apply, void* user_data, const char* exportVar)
  {
    core->AddFunction(name, params, apply, user_data, exportVar);
  }

  char* __stdcall ListAutoloadDirs()
  {
    return core->ListAutoloadDirs();
  }

  char* __stdcall ListAutoloadedFunctions()
  {
    return core->ListAutoloadedFunctions();
  }

  void __stdcall SetFilterProp(const char* filter, const char* key, const AVSValue& value, int mode)
  {
    core->SetFilterProp(filter, key, value, mode);
  }

  void __stdcall SetFilterPropConditional(const char* filter, const char* param_name, const AVSValue& param_match,
                                          const char* key, const AVSValue& value, int mode)
  {
    core->SetFilterPropConditional(filter, param_name, param_match, key, value, mode);
  }

  const char* __stdcall GetFilterProps()
  {
    return core->GetFilterProps();
  }

  void __stdcall SetFilterPropPassthrough(const char* filter)
  {
    core->SetFilterPropPassthrough(filter);
  }

  std::shared_ptr<const BitmapFont> __stdcall GetCachedBitmapFont(int size, const char* name, bool bold)
  {
    return core->GetCachedBitmapFont(size, name, bold);
  }

  int __stdcall IncrImportDepth()
  {
    return ++DISPATCH(ImportDepth);
  }

  int __stdcall DecrImportDepth()
  {
    return --DISPATCH(ImportDepth);
  }

  size_t  __stdcall GetEnvProperty(AvsEnvProperty prop)
  {
    switch (prop)
    {
    case AEP_THREAD_ID:
      return DISPATCH(thread_id);
    case AEP_SUPPRESS_THREAD:
      return ThreadCallState::InvokeDepth();
    case AEP_GETFRAME_RECURSIVE:
      return ThreadCallState::FrameDepth();
    default:
      return core->GetEnvProperty(prop);
    }
  }

  void __stdcall SetFilterMTMode(const char* filter, MtMode mode, bool force)
  {
    core->SetFilterMTMode(filter, mode, force);
  }

  MtMode __stdcall GetFilterMTMode(const Function* filter, bool* is_forced) const
  {
    return core->GetFilterMTMode(filter, is_forced);
  }

  bool __stdcall FilterHasMtMode(const Function* filter) const
  {
    return core->FilterHasMtMode(filter);
  }

  IJobCompletion* __stdcall NewCompletion(size_t capacity)
  {
    return core->NewCompletion(capacity);
  }

  void __stdcall ParallelJob(ThreadWorkerFuncPtr jobFunc, void* jobData, IJobCompletion* completion)
  {
    core->ParallelJob(jobFunc, jobData, completion, this);
  }

  void __stdcall ParallelJob(ThreadWorkerFuncPtr jobFunc, void* jobData, IJobCompletion* completion, InternalEnvironment* env)
  {
    core->ParallelJob(jobFunc, jobData, completion, env);
  }

  ClipDataStore* __stdcall ClipData(IClip* clip)
  {
    return core->ClipData(clip);
  }

  MtMode __stdcall GetDefaultMtMode() const
  {
    return core->GetDefaultMtMode();
  }

  void __stdcall SetLogParams(const char* target, int level, bool utf8)
  {
    core->SetLogParams(target, level, utf8);
  }

  // stdcall calling convention is not supported on variadic function
  void LogMsg(int level, const char* fmt, ...)
  {
    va_list val;
    va_start(val, fmt);
    core->LogMsg_valist(level, fmt, val);
    va_end(val);
  }

  void __stdcall LogMsg_valist(int level, const char* fmt, va_list va)
  {
    core->LogMsg_valist(level, fmt, va);
  }

  // stdcall calling convention is not supported on variadic function
  void LogMsgOnce(const OneTimeLogTicket& ticket, int level, const char* fmt, ...)
  {
    va_list val;
    va_start(val, fmt);
    core->LogMsgOnce_valist(ticket, level, fmt, val);
    va_end(val);
  }

  void __stdcall LogMsgOnce_valist(const OneTimeLogTicket& ticket, int level, const char* fmt, va_list va)
  {
    core->LogMsgOnce_valist(ticket, level, fmt, va);
  }

  void __stdcall SetMaxCPU(const char *features)
  {
    core->SetMaxCPU(features);
  }

  void __stdcall SetGraphAnalysis(bool enable)
  {
    core->SetGraphAnalysis(enable);
  }

  int __stdcall SetMemoryMax(AvsDeviceType type, int index, int mem)
  {
    return core->SetMemoryMax(type, index, mem);
  }

  PDevice __stdcall GetDevice(AvsDeviceType device_type, int device_index) const
  {
    return core->GetDevice(device_type, device_index);
  }

  PDevice __stdcall GetDevice() const
  {
    return DISPATCH(currentDevice);
  }

  AvsDeviceType __stdcall GetDeviceType() const
  {
    return DISPATCH(currentDevice)->device_type;
  }

  int __stdcall GetDeviceId() const
  {
    return DISPATCH(currentDevice)->device_id;
  }

  int __stdcall GetDeviceIndex() const
  {
    return DISPATCH(currentDevice)->device_index;
  }

  void* __stdcall GetDeviceStream() const
  {
    return DISPATCH(currentDevice)->GetComputeStream();;
  }

  PVideoFrame __stdcall NewVideoFrameOnDevice(const VideoInfo& vi, int align, Device* device)
  {
    return core->NewVideoFrameOnDevice(vi, align, device);
  }

  // shortcut to the above
  PVideoFrame __stdcall NewVideoFrame(const VideoInfo& vi)
  {
    return NewVideoFrameOnDevice(vi, FRAME_ALIGN, DISPATCH(currentDevice));
  }

  // shortcut to the above
  PVideoFrame __stdcall NewVideoFrame(const VideoInfo& vi, const PDevice& device)
  {
    return NewVideoFrameOnDevice(vi, FRAME_ALIGN, (Device*)(void*)device);
  }

  // variants with frame property source
  PVideoFrame __stdcall NewVideoFrameOnDevice(const VideoInfo& vi, int align, Device* device, const PVideoFrame *prop_src)
  {
    return core->NewVideoFrameOnDevice(vi, align, device, prop_src);
  }

  // shortcut to the above
  PVideoFrame __stdcall NewVideoFrame(const VideoInfo& vi, const PVideoFrame* prop_src)
  {
    return NewVideoFrameOnDevice(vi, FRAME_ALIGN, DISPATCH(currentDevice), prop_src);
  }

  // shortcut to the above
  PVideoFrame __stdcall NewVideoFrame(const VideoInfo& vi, const PDevice& device, const PVideoFrame* prop_src)
  {
    return NewVideoFrameOnDevice(vi, FRAME_ALIGN, (Device*)(void*)device, prop_src);
  }

  PVideoFrame __stdcall GetOnDeviceFrame(const PVideoFrame& src, Device* device)
  {
    return core->GetOnDeviceFrame(src, device);
  }


  ThreadPool* __stdcall NewThreadPool(size_t nThreads)
  {
    return core->NewThreadPool(nThreads);
  }


  void __stdcall AddRef() {
    InterlockedIncrement(&DISPATCH(refcount));
  }

  void __stdcall Release() {
    if (InterlockedDecrement(&DISPATCH(refcount)) == 0) {
      delete this;
    }
  }

  void __stdcall IncEnvCount() {
    core->IncEnvCount();
  }

  void __stdcall DecEnvCount() {
    core->DecEnvCount();
  }

  ConcurrentVarStringFrame* __stdcall GetTopFrame()
  {
    return core->GetTopFrame();
  }

  void __stdcall SetCacheMode(CacheMode mode)
  {
    core->SetCacheMode(mode);
  }

  CacheMode __stdcall GetCacheMode()
  {
    return core->GetCacheMode();
  }

  bool __stdcall GetSupressCaching()
  {
    return ThreadCallState::SuppressCaching();
  }

  void __stdcall SetSupressCaching(bool suppress)
  {
    ThreadCallState::SetSuppressCaching(suppress);
  }

  size_t __stdcall GetInvokeStackSize()
  {
    return core->GetInvokeStackSize();
  }

  void __stdcall SetDeviceOpt(DeviceOpt opt, int val)
  {
    core->SetDeviceOpt(opt, val);
  }

  void __stdcall UpdateFunctionExports(const char* funcName, const char* funcParams, const char *exportVar)
  {
    if (GetThreadId() != 0 || GetFrameRecursiveCount() != 0) {
      // no need to export function at runtime
      return;
    }
    core->UpdateFunctionExports(funcName, funcParams, exportVar);
  }


  InternalEnvironment* __stdcall NewThreadScriptEnvironment(int thread_id)
  {
    return new ThreadScriptEnvironment(thread_id, core, coreTLS);
  }

  int __stdcall GetThreadId() {
    return DISPATCH(thread_id);
  }

  int __stdcall GetFrameRecursiveCount() {
    return ThreadCallState::FrameDepth();
  }

  int __stdcall GetSuppressThreadCount() {
    return ThreadCallState::InvokeDepth();
  }

  bool __stdcall GetScriptUtf8() {
    return ThreadCallState::ScriptUtf8();
  }

  FilterGraphNode*& GetCurrentGraphNode() {
    return DISPATCH(currentGraphNode);
  }

  int __stdcall VarAccess(const char* name, int scope, VarAccessFn fn, void* ctx)
  {
    if (DISPATCH(closing)) return -1;
    return DISPATCH(var_table).Access(name, scope, [fn, ctx](AVSValue& v) { return fn(v, ctx); });
  }

  bool __stdcall SetVarMove(const char* name, AVSValue& val, bool global)
  {
    if (DISPATCH(closing)) return true; // as SetVar
    return DISPATCH(var_table).SetMove(name, val, global);
  }

  bool __stdcall IsBuiltinOverridden(const char* name)
  {
    // the order of ScriptEnvironment::Lookup: function variable, then plugin and script functions,
    // then the built-in ones. No autoload here: Lookup finds the built-in before it would autoload.
    AVSValue v;
    if (GetVarTry(name, &v) && v.IsFunction())
      return true;
    return core->PluginFunctionExists(name);
  }

#undef DISPATCH
#undef IFNULL
};

#ifdef AVS_POSIX
static uint64_t posix_get_physical_memory() {
  uint64_t ullTotalPhys;
#if defined(AVS_MACOS)
  size_t len;
  sysctlbyname("hw.memsize", nullptr, &len, nullptr, 0);
  int64_t memsize;
  sysctlbyname("hw.memsize", (void*)&memsize, &len, nullptr, 0);
  ullTotalPhys = memsize;
#elif defined(AVS_BSD)
  size_t len;
  int64_t memsize;
#if !defined(__OpenBSD__)
// OpenBSD doesn't have sysctlbyname at all, so this needs to be
// ported to plain sysctl.
  sysctlbyname("hw.physmem", nullptr, &len, nullptr, 0);
  sysctlbyname("hw.physmem", (void*)&memsize, &len, nullptr, 0);
#else
  sysctl((const int *)HW_PHYSMEM, 4, nullptr, &len, nullptr, 0);
  sysctl((const int *)HW_PHYSMEM, 4, (void*)&memsize, &len, nullptr, 0);
#endif
  ullTotalPhys = memsize;
#elif defined(AVS_HAIKU)
  system_info sysinf;
  get_system_info(&sysinf);
  ullTotalPhys = PAGESIZE * sysinf.max_pages;
#else
  // linux
  struct sysinfo info;
  if (sysinfo(&info) != 0) {
    throw AvisynthError("sysinfo: error reading system statistics");
  }
  ullTotalPhys = (uint64_t)info.totalram * info.mem_unit;
#endif
  return ullTotalPhys;
}

static int64_t posix_get_available_memory() {
  int64_t memory;

  long nPageSize = sysconf(_SC_PAGE_SIZE);
  int64_t nAvailablePhysicalPages;

#if defined(AVS_MACOS)
  vm_statistics64_data_t vmstats;
  mach_msg_type_number_t vmstatsz = HOST_VM_INFO64_COUNT;
  host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info_t)&vmstats, &vmstatsz);
  nAvailablePhysicalPages = vmstats.free_count;
#elif defined(AVS_BSD)
#if !defined(__OpenBSD__)
// OpenBSD does not have sysctlbyname
  size_t nAvailablePhysicalPagesLen = sizeof(nAvailablePhysicalPages);
  sysctlbyname("vm.stats.vm.v_free_count", &nAvailablePhysicalPages, &nAvailablePhysicalPagesLen, NULL, 0);
#endif
#elif defined(AVS_HAIKU)
  system_info sysinf;
  get_system_info(&sysinf);
  nAvailablePhysicalPages = sysinf.free_memory;
#else // Linux
  nAvailablePhysicalPages = sysconf(_SC_AVPHYS_PAGES);
#endif

  memory = nPageSize * nAvailablePhysicalPages;

  return memory;
}
#endif

static uint64_t ConstrainMemoryRequest(uint64_t requested)
{
  // Get system memory information
#ifdef AVS_WINDOWS // needs linux alternative
  MEMORYSTATUSEX memstatus;
  memstatus.dwLength = sizeof(memstatus);
  GlobalMemoryStatusEx(&memstatus);

  // mem_limit is the largest amount of memory that makes sense to use.
  // We don't want to use more than the virtual address space,
  // and we also don't want to start paging to disk.
  uint64_t mem_limit = min(memstatus.ullTotalVirtual, memstatus.ullTotalPhys);

  uint64_t mem_sysreserve = 0;
  if (memstatus.ullTotalPhys > memstatus.ullTotalVirtual)
  {
    // We are probably running on a 32bit OS system where the virtual space is capped to
    // much less than what the system can use, so it is enough to reserve only a small amount.
    mem_sysreserve = 128 * 1024 * 1024ull;
  }
  else
  {
    // We could probably use up all the RAM in our single application,
    // so reserve more to leave some RAM for other apps and the OS too.
    mem_sysreserve = 1024 * 1024 * 1024ull;
  }

  // Cap memory_max to at most mem_sysreserve less than total, but at least to 64MB.
  return clamp(requested, (uint64_t)64 * 1024 * 1024, mem_limit - mem_sysreserve);
#else
  // copied over from AvxSynth, check against current code!!!

  // Check#1
  // AvxSynth returned simply the actual total_available memory
  // this part is trying to fine tune it, considering that
  // - total_available may contain swap area which we do not want to use FIXME: check it!
  // - leave some memory for other processes (1 GB for x64, 128MB for 32 bit)

  uint64_t physical_memory = posix_get_physical_memory();
  uint64_t total_available = posix_get_available_memory();
  // We don't want to use more than the virtual address space,
  // and we also don't want to start paging to disk.
  uint64_t mem_limit = min(total_available, physical_memory);

  // We could probably use up all the RAM in our single application,
  // so reserve more to leave some RAM for other apps and the OS too.
  const bool isX64 = sizeof(void*) == 8;
  uint64_t mem_sysreserve = isX64 ? (uint64_t)1024 * 1024 * 1024 : (uint64_t)128 * 1024 * 1024;

  // Cap memory_max to at most mem_sysreserve less than total, but at least to 64MB.
  uint64_t allowed_memory = clamp(requested, (uint64_t)64 * 1024 * 1024, mem_limit - mem_sysreserve);
#if 0
  const int DIV = 1024 * 1024;
  fprintf(stdout, "requested= %" PRIu64 " MB\r\n", requested / DIV);
  fprintf(stdout, "physical_memory= %" PRIu64 " MB\r\n", physical_memory / DIV);
  fprintf(stdout, "total_available= %" PRIu64 " MB\r\n", total_available / DIV);
  fprintf(stdout, "mem_limit= %" PRIu64 " MB\r\n", mem_limit / DIV);
  fprintf(stdout, "mem_sysreserve= %" PRIu64 " MB\r\n", mem_sysreserve / DIV);
  fprintf(stdout, "allowed_memory= %" PRIu64 " MB\r\n", allowed_memory / DIV);
  /*For a computer with 16GB RAM, 64 bit OS
    No SetMemoryMax, where default max request is 4GB on x64
      requested= 4072 MB
      physical_memory= 16291 MB
      total_available= 7640 MB
      mem_limit= 7640 MB
      mem_sysreserve= 1024 MB
      allowed_memory= 4072 MB
    Using SetmemoryMax(10000)
      requested= 10000 MB
      physical_memory= 16291 MB
      total_available= 7667 MB
      mem_limit= 7667 MB
      mem_sysreserve= 1024 MB
      allowed_memory= 6643 MB
  */
#endif
  return allowed_memory;
#endif

}

IJobCompletion* ScriptEnvironment::NewCompletion(size_t capacity)
{
  return new JobCompletion(capacity);
}

ScriptEnvironment::ScriptEnvironment()
  : threadEnv(),
  at_exit(),
  thread_pool(NULL),
  plugin_manager(NULL),
  EnvCount(0),
  PlanarChromaAlignmentState(true),   // Change to "true" for 2.5.7
  hrfromcoinit(E_FAIL), coinitThreadId(0),
  Devices(),
  FrontCache(NULL),
  nTotalThreads(1),
  nMaxFilterInstances(1),
  LogLevel(LOGLEVEL_NONE),
  graphAnalysisEnable(false),
  cacheMode(CACHE_DEFAULT)
{
#ifdef XP_TLS
  if(dwTlsIndex == TLS_OUT_OF_INDEXES)
    throw("ScriptEnvironment: TlsAlloc failed on DLL load");
#endif

  cpuFlagsEx = ::GetCPUFlagsEx();
  cache_size_L2 = ::GetL2CacheSize();

  try {
#ifdef AVS_WINDOWS
    // Make sure COM is initialised
    hrfromcoinit = CoInitialize(NULL);
    // If it was already init'd then decrement
    // the use count and leave it alone!
    if (hrfromcoinit == S_FALSE) {
      hrfromcoinit = E_FAIL;
      CoUninitialize();
    }
    // Remember our threadId.
    coinitThreadId = GetCurrentThreadId();
#endif

    threadEnv = std::unique_ptr<ThreadScriptEnvironment>(new ThreadScriptEnvironment(0, this, nullptr));
    Devices = std::unique_ptr<DeviceManager>(new DeviceManager(threadEnv.get()));

    // calc frame align
    frame_align = plane_align = FRAME_ALIGN;
#ifdef ENABLE_CUDA
    for (int i = 0, end = Devices->GetNumDevices(DEV_TYPE_CUDA); i < end; ++i) {
      int align, pitchAlign;
      Devices->GetDevice(DEV_TYPE_CUDA, i)->GetAlignmentRequirement(&align, &pitchAlign);
      frame_align = max(frame_align, pitchAlign);
      plane_align = max(plane_align, align);
    }
#endif

    auto cpuDevice = Devices->GetCPUDevice();
    threadEnv->GetTLS()->currentDevice = cpuDevice;

#ifdef AVS_WINDOWS
    MEMORYSTATUSEX memstatus;
    memstatus.dwLength = sizeof(memstatus);
    GlobalMemoryStatusEx(&memstatus);
    cpuDevice->memory_max = ConstrainMemoryRequest(memstatus.ullTotalPhys / 4);
#endif
#ifdef AVS_POSIX
    uint64_t ullTotalPhys = posix_get_physical_memory();
    cpuDevice->memory_max = ConstrainMemoryRequest(ullTotalPhys / 4);
    // fprintf(stdout, "Total physical memory= %" PRIu64 ", after constraint=%" PRIu64 "\r\n", ullTotalPhys, memory_max);
    // Total physical memory = 17083355136, after constraint = 7274700800
#endif
    const bool isX64 = sizeof(void*) == 8;
    cpuDevice->memory_max = min(cpuDevice->memory_max, (uint64_t)((isX64 ? 4096 : 1024) * (1024 * 1024ull)));  // at start, cap memory usage to 1GB(x86)/4GB (x64)
    cpuDevice->memory_used = 0ull;

    top_frame.Set("true", true);
    top_frame.Set("false", false);
    top_frame.Set("yes", true);
    top_frame.Set("no", false);
    top_frame.Set("last", AVSValue());

    top_frame.Set("$ScriptName$", AVSValue());
    top_frame.Set("$ScriptFile$", AVSValue());
    top_frame.Set("$ScriptDir$", AVSValue());
    top_frame.Set("$ScriptNameUtf8$", AVSValue());
    top_frame.Set("$ScriptFileUtf8$", AVSValue());
    top_frame.Set("$ScriptDirUtf8$", AVSValue());

    plugin_manager = new PluginManager(threadEnv.get());
#ifdef AVS_WINDOWS
    plugin_manager->AddAutoloadDir("USER_PLUS_PLUGINS", false);
    plugin_manager->AddAutoloadDir("MACHINE_PLUS_PLUGINS", false);
    plugin_manager->AddAutoloadDir("USER_CLASSIC_PLUGINS", false);
    plugin_manager->AddAutoloadDir("MACHINE_CLASSIC_PLUGINS", false);
#else
    // system_avs_plugindir relies on install path, it and user_avs_plugindir_configurable get
    // defined in avisynth_conf.h.in when configuring.

    if(std::getenv("HOME")) {
        std::string user_avs_plugindir = std::getenv("HOME");
        std::string user_avs_plugindir_local = std::getenv("HOME");
        std::string user_avs_dirname = "/.avisynth";

        user_avs_plugindir.append(user_avs_dirname);

        user_avs_plugindir_local.append("/").append(user_avs_plugindir_configurable);

        plugin_manager->AddAutoloadDir(user_avs_plugindir, false);
        plugin_manager->AddAutoloadDir(user_avs_plugindir_local, false);
    }

    if (std::getenv("LD_LIBRARY_PATH")) {
        std::string ldrel_avs_plugindir, ldrel_stor;
        ldrel_avs_plugindir.append(std::getenv("LD_LIBRARY_PATH"));

        std::istringstream ldrelin(ldrel_avs_plugindir);

        while(getline(ldrelin, ldrel_stor, ':')) {
            ldrel_stor.append("/avisynth");
            plugin_manager->AddAutoloadDir(ldrel_stor, false);
        }
    }

    plugin_manager->AddAutoloadDir(system_avs_plugindir, false);
#endif

    top_frame.Set("LOG_ERROR", (int)LOGLEVEL_ERROR);
    top_frame.Set("LOG_WARNING", (int)LOGLEVEL_WARNING);
    top_frame.Set("LOG_INFO",    (int)LOGLEVEL_INFO);
    top_frame.Set("LOG_DEBUG",   (int)LOGLEVEL_DEBUG);

    top_frame.Set("DEV_TYPE_CPU", (int)DEV_TYPE_CPU);
    top_frame.Set("DEV_TYPE_CUDA", (int)DEV_TYPE_CUDA);

    top_frame.Set("CACHE_FAST_START", (int)CACHE_FAST_START);
    top_frame.Set("CACHE_OPTIMAL_SIZE", (int)CACHE_OPTIMAL_SIZE);
    top_frame.Set("DEV_CUDA_PINNED_HOST", (int)DEV_CUDA_PINNED_HOST);
    top_frame.Set("DEV_FREE_THRESHOLD", (int)DEV_FREE_THRESHOLD);

    InitMT();
    thread_pool = new ThreadPool(std::thread::hardware_concurrency(), 1, threadEnv.get());

    ExportBuiltinFilters();

    clip_data.max_load_factor(0.8f);
    LogTickets.max_load_factor(0.8f);
  }
  catch (const AvisynthError& err) {
#ifdef AVS_WINDOWS
    if (SUCCEEDED(hrfromcoinit)) {
      hrfromcoinit = E_FAIL;
      CoUninitialize();
    }
#endif
    // Needs must, to not loose the text we
    // must leak a little memory.
    throw AvisynthError(_strdup(err.msg));
  }
}

MtMode ScriptEnvironment::GetDefaultMtMode() const
{
  return DefaultMtMode;
}

void ScriptEnvironment::InitMT()
{
  top_frame.Set("MT_NICE_FILTER", (int)MT_NICE_FILTER);
  top_frame.Set("MT_MULTI_INSTANCE", (int)MT_MULTI_INSTANCE);
  top_frame.Set("MT_SERIALIZED", (int)MT_SERIALIZED);
  top_frame.Set("MT_SPECIAL_MT", (int)MT_SPECIAL_MT);
}

ScriptEnvironment::~ScriptEnvironment() {

  _RPT0(0, "~ScriptEnvironment() called.\n");

  auto tls = threadEnv->GetTLS();
  tls->closing = true;

  delete thread_pool;

  tls->var_table.Clear();
  top_frame.Clear();

  // There can be a circular reference between the Prefetcher and the
  // TLS PopContext() variables of the threads started by it. Normally
  // this doesn't happen, but it can for example when somebody
  // sets 'last' in a TLS (see ScriptClip for a specific example).
  // This circular reference causes leaks, so we call
  // Destroy() on the prefetcher, which will in turn terminate all
  // its TLS stuff and break the chain.
  for (auto& pool : ThreadPoolRegistry) {
    pool->Join();
  }
  ThreadPoolRegistry.clear();

  // Give every one their last wish, now that no worker thread is running.
  // The AtExit functions delete the bodies of script functions and free the buffers of filters
  // (e.g. the Levels lookup tables). They must not run earlier: until the variables are cleared and
  // the pools are joined, a Prefetch clip held in a script variable can still have worker threads
  // running such a filter or a ScriptClip that calls a script function.
  at_exit.Execute(threadEnv.get());

  GlobalLockManager::on_environment_exit(this); // V12

  // Clear all frame properties before the final FrameRegistry cleanup.
  // Frame properties can hold PVideoFrame references, so the order of freeing matters.
  // The final cleanup frees frame buffers in buffer size order. A frame held in the properties of
  // a frame that comes later in this order loses its buffer first. When the container frame is then
  // deleted, releasing its properties hits the already freed buffer and crashes.
  // The frames are collected first and their properties are released after the registry walk.
  // Why: releasing a clip property may run filter destructors, which could modify the registry
  // while we are iterating it. (PClip objects are also valid frame property elements.)
  {
    std::vector<VideoFrame*> frames_with_props;
    for (auto& it : FrameRegistry2)
      for (auto& it2 : it.second)
        for (auto& it3 : it2.second)
          if (it3.frame->properties)
            frames_with_props.push_back(it3.frame);
    for (VideoFrame* frame : frames_with_props)
      frame->properties->clear();
  }

  // delete ThreadScriptEnvironment
  threadEnv = nullptr;

  // check ThreadScriptEnvironment leaks
  if (EnvCount > 0) {
    LogMsg(LOGLEVEL_WARNING, "ThreadScriptEnvironment leaks.");
  }

#if 0
  // check clip leaks DoDumpGraph
  if (std::find_if(GraphNodeRegistry.begin(), GraphNodeRegistry.end(),
    [](FilterGraphNode* node) { return node != nullptr; }) != GraphNodeRegistry.end())
  {
    // This is dangerous operation because thread's string is destroyed
    // and may be there are dangling string pointer which results in access violation.
    MinimumScriptEnvironment env(&top_frame);
    DoDumpGraph(GraphNodeRegistry, "clip_leaks.txt", &env);
  }
#endif


#ifdef _DEBUG
  // LogMsg(LOGLEVEL_DEBUG, "We are before FrameRegistryCleanup");
  // ListFrameRegistry(0,10000000000000ull, true, device); // list all
#endif
  // and deleting the frame buffer from FrameRegistry2 as well
  // but before the environment destruction let's count how many frame references are still alive
  int leaked_frames = 0;
  for (auto &it: FrameRegistry2)
  {
    for (auto &it2: it.second)
  {
      VFBStorage *vfb = static_cast<VFBStorage*>(it2.first);
      delete vfb;
      // iterate through frames belonging to this vfb
      for (auto &it3: it2.second)
      {
        VideoFrame *frame = it3.frame;

        frame->vfb = 0;

        //assert(0 == frame->refcount);
        if (0 == frame->refcount)
        {
          delete frame;
        }
        else
        {
          ++leaked_frames; // still referenced, not released 
        }
      } // it3
    } // it2
  } // it

  if (leaked_frames > 0) {
    // frames still referenced here were not released by the host application or plugin
    // before the script environment was destroyed
    LogMsg(LOGLEVEL_WARNING, "A plugin or the host application might be causing memory leaks: "
      "%d video frame(s) were not released before the script environment was destroyed.", leaked_frames);
  }

  delete plugin_manager;

#ifdef AVS_WINDOWS // COM is Win32-specific
  // If we init'd COM and this is the right thread then release it
  // If it's the wrong threadId then tuff, nothing we can do.
  if (SUCCEEDED(hrfromcoinit) && (coinitThreadId == GetCurrentThreadId())) {
    hrfromcoinit = E_FAIL;
    CoUninitialize();
  }
#endif

}

void ScriptEnvironment::SetLogParams(const char* target, int level, bool utf8)
{
  if (nullptr == target) {
    target = "stderr";
  }

  if (-1 == level) {
    level = LOGLEVEL_INFO;
  }

  if (LogFileStream.is_open()) {
    LogFileStream.close();
  }

  LogLevel = LOGLEVEL_NONE;

  if (!streqi(target, "stderr") && !streqi(target, "stdout")) {
#ifdef AVS_WINDOWS
    if (utf8)
      LogFileStream.open(Utf8ToWideChar(target).get(), std::ofstream::out | std::ofstream::app);
    else
#endif
      LogFileStream.open(target, std::ofstream::out | std::ofstream::app);
    if (LogFileStream.fail()) {
#ifdef AVS_WINDOWS
      // file names in messages are UTF-8 (as in Import, AviSource)
      const std::string target_msg = utf8 ? std::string(target) : std::string(AnsiToUtf8(target).get());
#else
      const std::string target_msg = target;
#endif
      this->ThrowError("SetLogParams: Could not open file \"%s\" for writing.", target_msg.c_str());
      return;
    }
  }

  LogLevel = level;
  LogTarget = target;
}

void ScriptEnvironment::LogMsg(int level, const char* fmt, ...)
{
  va_list val;
  va_start(val, fmt);
  LogMsg_valist(level, fmt, val);
  va_end(val);
}

void ScriptEnvironment::LogMsg_valist(int level, const char* fmt, va_list va)
{
  // Don't output message if our logging level is not high enough
  if (level > LogLevel) {
    return;
  }

  // Setup string prefixes for output messages
  const char* levelStr = nullptr;
  uint16_t levelAttr;
  switch (level)
  {
  case LOGLEVEL_ERROR:
    levelStr = "ERROR: ";
#ifdef AVS_WINDOWS // FOREGROUND_* is Windows-specific
    levelAttr = FOREGROUND_INTENSITY | FOREGROUND_RED;
#endif
    break;
  case LOGLEVEL_WARNING:
    levelStr = "WARNING: ";
#ifdef AVS_WINDOWS // FOREGROUND_* is Windows-specific
    levelAttr = FOREGROUND_INTENSITY | FOREGROUND_GREEN | FOREGROUND_RED;
#endif
    break;
  case LOGLEVEL_INFO:
    levelStr = "INFO: ";
#ifdef AVS_WINDOWS // FOREGROUND_* is Windows-specific
    levelAttr = FOREGROUND_INTENSITY | FOREGROUND_GREEN | FOREGROUND_BLUE;
#endif
    break;
  case LOGLEVEL_DEBUG:
    levelStr = "DEBUG: ";
#ifdef AVS_WINDOWS // FOREGROUND_* is Windows-specific
    levelAttr = FOREGROUND_INTENSITY | FOREGROUND_BLUE | FOREGROUND_RED;
#endif
    break;
  default:
    this->ThrowError("LogMsg: level argument must be between 1 and 4.");
    break;
  }

  // Prepare message output target
  std::ostream* targetStream = nullptr;
#ifdef AVS_WINDOWS
  void* hConsole = GetStdHandle(STD_ERROR_HANDLE);
#else
  void* hConsole = stderr;
#endif

  if (streqi("stderr", LogTarget.c_str()))
  {
#ifdef AVS_WINDOWS
    hConsole = GetStdHandle(STD_ERROR_HANDLE);
#else
    hConsole = stderr;
#endif
    targetStream = &std::cerr;
  }
  else if (streqi("stdout", LogTarget.c_str()))
  {
#ifdef AVS_WINDOWS // linux alternative?
    hConsole = GetStdHandle(STD_OUTPUT_HANDLE);
#else
    hConsole = stdout;
#endif
    targetStream = &std::cout;
  }
  else if (LogFileStream.is_open())
  {
    targetStream = &LogFileStream;
  }
  else
  {
    // Logging not yet set up (SetLogParams() not yet called).
    // Do nothing.
    return;
  }

  // Format our message string
  std::string msg = FormatString(fmt, va);

#ifdef AVS_WINDOWS
  // Save current console attributes so that we can restore them later
  CONSOLE_SCREEN_BUFFER_INFO Info;
  GetConsoleScreenBufferInfo(hConsole, &Info);
#endif

  // Do the output
  std::lock_guard<std::mutex> lock(string_mutex);
  *targetStream << "---------------------------------------------------------------------" << std::endl;
#ifdef AVS_WINDOWS
  SetConsoleTextAttribute(hConsole, levelAttr);
#endif
  *targetStream << levelStr;
#ifdef AVS_WINDOWS
  SetConsoleTextAttribute(hConsole, Info.wAttributes);
#endif
  *targetStream << msg << std::endl;
  targetStream->flush();
}

void ScriptEnvironment::LogMsgOnce(const OneTimeLogTicket& ticket, int level, const char* fmt, ...)
{
  va_list val;
  va_start(val, fmt);
  LogMsgOnce_valist(ticket, level, fmt, val);
  va_end(val);
}

void ScriptEnvironment::LogMsgOnce_valist(const OneTimeLogTicket& ticket, int level, const char* fmt, va_list va)
{
  if (LogTickets.end() == LogTickets.find(ticket))
  {
    LogMsg_valist(level, fmt, va);
    LogTickets.insert(ticket);
  }
}

void ScriptEnvironment::SetMaxCPU(const char* features)
{
#if defined(ARM64)
  enum CPUlevel {
    CL_NONE,
    CL_NEON,
    CL_DOTPROD,
    CL_SVE2,
    CL_I8MM,
    CL_SVE2_1
  };
#elif defined(X86_32) || defined(X86_64)
  enum CPUlevel {
    CL_NONE,
    CL_MMX,
    CL_SSE,
    CL_SSE2,
    CL_SSE3,
    CL_SSSE3,
    CL_SSE4_1,
    CL_SSE4_2,
    CL_AVX,
    CL_AVX2,
    CL_AVX512_BASE,
    CL_AVX512_FAST
  };
#else
  enum CPUlevel {
    CL_NONE
  };
#endif

  std::string s;
  const int len = (int)strlen(features);
  s.resize(len);
  for (int i = 0; i < len; i++)
    s[i] = asciiToLower(features[i]);

  int64_t cpu_flags = GetCPUFlagsEx();

  std::vector<std::string> tokens;
  std::size_t start = 0, end = 0;
  while ((end = s.find(',', start)) != std::string::npos) {
    if (end != start) {
      tokens.push_back(s.substr(start, end - start));
    }
    start = end + 1;
  }
  if (end != start) {
    tokens.push_back(s.substr(start));
  }

  for (auto token : tokens)
  {
    token = trim(token);
    if (token.empty()) continue;

    int mode = 0; // limit

    char ch = token[token.size() - 1];
    if (ch == '-') mode = -1; // remove
    else if (ch == '+') mode = 1; // add

    if (mode != 0)
      token.resize(token.size() - 1);

    CPUlevel cpulevel = CL_NONE;

    const char* t = token.c_str();

    if (streqi(t, "") || streqi(t, "none")) cpulevel = CL_NONE;
#if defined(ARM64)
    else if (streqi(t, "neon")) cpulevel = CL_NEON;
    else if (streqi(t, "dotprod")) cpulevel = CL_DOTPROD;
    else if (streqi(t, "sve2")) cpulevel = CL_SVE2;
    else if (streqi(t, "i8mm")) cpulevel = CL_I8MM;
    else if (streqi(t, "sve2.1")) cpulevel = CL_SVE2_1;
    // i8mm is an optional feature, independent of sve2 and of the architecture level
    else ThrowError("SetMaxCPU error: cpu level must be empty or none, neon, dotprod, sve2, i8mm or sve2.1 (%s)", t);
#elif defined(X86_32) || defined(X86_64)
    else if (streqi(t, "mmx")) cpulevel = CL_MMX;
    else if (streqi(t, "sse")) cpulevel = CL_SSE;
    else if (streqi(t, "sse2")) cpulevel = CL_SSE2;
    else if (streqi(t, "sse3")) cpulevel = CL_SSE3;
    else if (streqi(t, "ssse3")) cpulevel = CL_SSSE3;
    else if (streqi(t, "sse4") || streqi(t, "sse4.1")) cpulevel = CL_SSE4_1;
    else if (streqi(t, "sse4.2")) cpulevel = CL_SSE4_2;
    else if (streqi(t, "avx")) cpulevel = CL_AVX;
    else if (streqi(t, "avx2")) cpulevel = CL_AVX2;
    else if (streqi(t, "avx512base")) cpulevel = CL_AVX512_BASE;
    else if (streqi(t, "avx512fast")) cpulevel = CL_AVX512_FAST;
    else ThrowError("SetMaxCPU error: cpu level must be empty or none, mmx, sse, sse2, sse3, ssse3, sse4 or sse4.1, sse4.2, avx, avx2, avx512base or avx512fast (%s)", t);
#else
    else ThrowError("SetMaxCPU error: cpu level must be empty or none (%s)", t);
#endif

    if (0 == mode) { // limit
      // A limit only switches off features, the ones above the given level; it never adds any.
#if defined(ARM64)
      // ARM features do not form a strict level hierarchy like x86: i8mm can be present or not
      // at different architecture levels. So i8mm is independent of the dotprod/sve2 chain, only the
      // "neon" (no extensions) and "none" limits switch it off; otherwise use "i8mm-".
      if (cpulevel == CL_I8MM) {
        // i8mm as a limit: no level meaning, nothing to switch off
      }
      else {
        if (cpulevel <= CL_SVE2) {
          cpu_flags &= ~CPUF_ARM_SVE2_1;
        }
        if (cpulevel <= CL_DOTPROD) {
          cpu_flags &= ~CPUF_ARM_SVE2;
        }
        if (cpulevel <= CL_NEON) {
          cpu_flags &= ~(CPUF_ARM_DOTPROD | CPUF_ARM_I8MM);
        }
        if (cpulevel <= CL_NONE) {
          cpu_flags &= ~CPUF_ARM_NEON; // switch off the most minimal feature
        }
      }

#elif defined(X86_32) || defined(X86_64)
      // group features: keep only the avx512 features of the group which are present
      // (setting the group bits would report features the CPU or an earlier limit does not have)
      if (cpulevel <= CL_AVX512_FAST)
        cpu_flags &= ~(CPUF_AVX512_MASK & ~CPUF_AVX512_FAST_ALL);
      if (cpulevel <= CL_AVX512_BASE)
        cpu_flags &= ~(CPUF_AVX512_MASK & ~CPUF_AVX512_BASE_ALL);
      // individual features
      if (cpulevel <= CL_AVX2) // just disable all avx512
        cpu_flags &= ~CPUF_AVX512_MASK;
      if (cpulevel <= CL_AVX)
        cpu_flags &= ~(CPUF_AVX2 | CPUF_FMA3 | CPUF_FMA4 | CPUF_F16C);
      if (cpulevel <= CL_SSE4_2)
        cpu_flags &= ~(CPUF_AVX); // switch off AVX, when max is sse4.2, other features already off
      if (cpulevel <= CL_SSE4_1)
        cpu_flags &= ~(CPUF_SSE4_2);
      if (cpulevel <= CL_SSSE3)
        cpu_flags &= ~(CPUF_SSE4_1);
      if (cpulevel <= CL_SSE3)
        cpu_flags &= ~(CPUF_SSSE3);
      if (cpulevel <= CL_SSE2)
        cpu_flags &= ~(CPUF_SSE3);
      if (cpulevel <= CL_SSE)
        cpu_flags &= ~(CPUF_SSE2);
      if (cpulevel <= CL_MMX)
        cpu_flags &= ~(CPUF_SSE | CPUF_INTEGER_SSE); // ?
      if (cpulevel <= CL_NONE)
        cpu_flags &= ~(CPUF_MMX);
#else
      // nothing to do, only "none" exists
#endif
    }
    else {
      int64_t current_flag;
      switch (cpulevel) {
#if defined(ARM64)
      case CL_SVE2_1: current_flag = CPUF_ARM_SVE2_1; break;
      case CL_I8MM: current_flag = CPUF_ARM_I8MM; break;
      case CL_SVE2: current_flag = CPUF_ARM_SVE2; break;
      case CL_DOTPROD: current_flag = CPUF_ARM_DOTPROD; break;
      case CL_NEON: current_flag = CPUF_ARM_NEON; break;
#elif defined(X86_32) || defined(X86_64)
      case CL_AVX512_FAST: current_flag = CPUF_AVX512_FAST_ALL; break;
      case CL_AVX512_BASE: current_flag = CPUF_AVX512_BASE_ALL; break;
      case CL_AVX2: current_flag = CPUF_AVX2 | CPUF_FMA3; break;
      case CL_AVX: current_flag = CPUF_AVX; break;
      case CL_SSE4_2: current_flag = CPUF_SSE4_2; break;
      case CL_SSE4_1: current_flag = CPUF_SSE4_1; break;
      case CL_SSSE3: current_flag = CPUF_SSSE3; break;
      case CL_SSE3: current_flag = CPUF_SSE3; break;
      case CL_SSE2: current_flag = CPUF_SSE2; break;
      case CL_SSE: current_flag = CPUF_SSE; break;
      case CL_MMX: current_flag = CPUF_MMX; break;
#else
        // nothing to do, only "none" exists
#endif
      default:
        current_flag = 0;
      }
      if (mode < 0) {
        if (0 != current_flag)
          cpu_flags &= ~current_flag; // sse2-: removes sse2
      }
      else
        cpu_flags |= current_flag; // avx2+: adds avx2 and fma3
      // limit to sse2 and avx2: "sse2,avx2+"
    }
  }

  cpuFlagsEx = cpu_flags;
}

ClipDataStore* ScriptEnvironment::ClipData(IClip *clip)
{
#if ( !defined(_MSC_VER) || (_MSC_VER < 1900) )
  return &(clip_data.emplace(clip, clip).first->second);
#else
  return &(clip_data.try_emplace(clip, clip).first->second);
#endif
}

void ScriptEnvironment::AdjustMemoryConsumption(size_t amount, bool minus)
{
  if (minus)
    Devices->GetCPUDevice()->memory_used -= amount;
  else
    Devices->GetCPUDevice()->memory_used += amount;
}

void ScriptEnvironment::ParallelJob(ThreadWorkerFuncPtr jobFunc, void* jobData, IJobCompletion* completion)
{
  thread_pool->QueueJob(jobFunc, jobData, threadEnv.get(), static_cast<JobCompletion*>(completion));
}

void ScriptEnvironment::ParallelJob(ThreadWorkerFuncPtr jobFunc, void* jobData, IJobCompletion* completion, InternalEnvironment* env)
{
  thread_pool->QueueJob(jobFunc, jobData, env, static_cast<JobCompletion*>(completion));
}

void ScriptEnvironment::SetFilterMTMode(const char* filter, MtMode mode, bool force)
{
  this->SetFilterMTMode(filter, mode, force ? MtWeight::MT_WEIGHT_2_USERFORCE : MtWeight::MT_WEIGHT_1_USERSPEC);
}

void ScriptEnvironment::SetFilterMTMode(const char* filter, MtMode mode, MtWeight weight)
{
  assert(NULL != filter);
  assert(strcmp("", filter) != 0);

  if (((int)mode <= (int)MT_INVALID)
    || ((int)mode >= (int)MT_MODE_COUNT))
  {
    throw AvisynthError("Invalid MT mode specified.");
  }

  if (streqi(filter, DEFAULT_MODE_SPECIFIER.c_str()))
  {
    DefaultMtMode = mode;
    return;
  }

  std::string name_to_register;
  std::string loading;
  {
    std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
    loading = plugin_manager->PluginLoading();
  }
  if (loading.empty())
    name_to_register = filter;
  else
    name_to_register = loading.append("_").append(filter);

  name_to_register = NormalizeString(name_to_register);

  auto it = MtMap.find(name_to_register);
  if (it != MtMap.end())
  {
    if ((int)weight >= (int)(it->second.second))
    {
      it->second.first = mode;
      it->second.second = weight;
    }
  }
  else
  {
    MtMap.emplace(name_to_register, std::make_pair(mode, weight));
  }
}

bool ScriptEnvironment::FilterHasMtMode(const Function* filter) const
{
  if (filter->name == nullptr) { // no named function
    return false;
  }
  const auto& end = MtMap.end();
  return (end != MtMap.find(NormalizeString(filter->canon_name)))
    || (end != MtMap.find(NormalizeString(filter->name)));
}

static bool isValidVSMapKey(const std::string& s); // forward

void ScriptEnvironment::SetFilterProp(const char* filter, const char* key, const AVSValue& value, int mode)
{
  assert(filter != nullptr && *filter != '\0');
  assert(key != nullptr);

  if (!isValidVSMapKey(std::string(key)))
    ThrowError("SetFilterProp: invalid property key '%s'. Must start with a letter or underscore, "
               "followed only by letters, digits and underscores.", key);

  if (mode != AVSPropAppendMode::PROPAPPENDMODE_REPLACE
    && mode != AVSPropAppendMode::PROPAPPENDMODE_APPEND
    && mode != AVSPropAppendMode::PROPAPPENDMODE_TOUCH)
    ThrowError("SetFilterProp: invalid mode %d for filter '%s', key '%s'.", mode, filter, key);

  std::string name_to_register;
  std::string loading;
  {
    std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
    loading = plugin_manager->PluginLoading();
  }
  if (loading.empty())
    name_to_register = filter;
  else
    name_to_register = loading + "_" + filter;

  name_to_register = NormalizeString(name_to_register);

  FilterPropMap[name_to_register].push_back(PropEntry{ std::string(key), value, mode, {}, AVSValue() });
}

void ScriptEnvironment::SetFilterPropConditional(const char* filter, const char* param_name,
  const AVSValue& param_match, const char* key, const AVSValue& value, int mode)
{
  assert(filter != nullptr && *filter != '\0');
  assert(param_name != nullptr && *param_name != '\0');
  assert(key != nullptr);

  if (!isValidVSMapKey(std::string(key)))
    ThrowError("SetFilterProp: invalid property key '%s'. Must start with a letter or underscore, "
               "followed only by letters, digits and underscores.", key);

  if (mode != AVSPropAppendMode::PROPAPPENDMODE_REPLACE
    && mode != AVSPropAppendMode::PROPAPPENDMODE_APPEND
    && mode != AVSPropAppendMode::PROPAPPENDMODE_TOUCH)
    ThrowError("SetFilterProp: invalid mode %d for filter '%s', key '%s'.", mode, filter, key);

  std::string name_to_register;
  std::string loading;
  {
    std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
    loading = plugin_manager->PluginLoading();
  }
  if (loading.empty())
    name_to_register = filter;
  else
    name_to_register = loading + "_" + filter;

  name_to_register = NormalizeString(name_to_register);

  FilterPropMap[name_to_register].push_back(PropEntry{ std::string(key), value, mode,
                                                        std::string(param_name), param_match });
}

void ScriptEnvironment::SetFilterPropPassthrough(const char* filter)
{
  assert(filter != nullptr && *filter != '\0');

  std::string name_to_register;
  std::string loading;
  {
    std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
    loading = plugin_manager->PluginLoading();
  }
  if (loading.empty())
    name_to_register = filter;
  else
    name_to_register = loading + "_" + filter;

  FilterPropPassthroughSet.insert(NormalizeString(name_to_register));
}

std::shared_ptr<const BitmapFont> ScriptEnvironment::GetCachedBitmapFont(int size, const char* name, bool bold)
{
  // Assemble lookup key: name|size|b or name|size|n
  const std::string key = std::string(name) + '|' + std::to_string(size) + (bold ? "|b" : "|n");
  // Reload a BDF font when its file was modified during the life of this environment. Off: such a change
  // is very unlikely, a script reload (a new environment) loads it again anyway; saves a file system call
  // per cache hit. The check is kept for an eventual use.
  constexpr bool check_file_change = false; // This is uber correct but really unneeded, and may slow down.

  // modification time of the file; false if not available (e.g. the file was removed)
  // a file system call, done only for external BDF fonts on a cache hit
  // file_time_type is kept as is, its representation is library dependent (e.g. 128 bit in libc++)
  // Note: the resolution can be 1 second (e.g. libstdc++ on Windows), a change within the same second is not seen.
  auto get_file_time = [name](fs::file_time_type& ftime) -> bool {
    std::error_code ec;
    ftime = fs::last_write_time(fs::path(name), ec);
    return !ec;
  };

  std::lock_guard<std::mutex> lock(font_cache_mutex);
  auto it = font_cache.find(key);
  if (it != font_cache.end()) {
    fs::file_time_type ftime;
    // optional file change check
    if (!check_file_change || !it->second.from_file || (get_file_time(ftime) && ftime == it->second.file_time))
      return it->second.font;
    // BDF file modified, removed or replaced: drop the stale entry, load again (fails like uncached loading
    // would). Existing filters keep their own reference to the old font.
    font_cache.erase(it);
  }
  std::shared_ptr<const BitmapFont> font = CreateBitmapFont(size, name, bold, false);
  if (font) { // not found: not cached, a BDF file may appear later
    // built-in fonts are found first by name, a file is used only when no built-in font matched
    FontCacheEntry entry{ font, font->IsFromFile(), fs::file_time_type() };
    if (check_file_change && entry.from_file && !get_file_time(entry.file_time))
      entry.from_file = false; // no file time: no reload check
    font_cache[key] = entry;
  }
  return font;
}

// JSON string literal: quotes, backslash and control characters escaped (UTF-8 bytes are kept)
static std::string JsonString(const char* s)
{
  std::string r = "\"";
  for (const char* p = s; *p; p++) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (c == '"') r += "\\\"";
    else if (c == '\\') r += "\\\\";
    else if (c == '\n') r += "\\n";
    else if (c == '\r') r += "\\r";
    else if (c == '\t') r += "\\t";
    else if (c < 0x20) {
      char buf[8];
      snprintf(buf, sizeof(buf), "\\u%04x", c);
      r += buf;
    }
    else r += static_cast<char>(c);
  }
  return r + "\"";
}

// JSON number of a floating point value, shortest exact form; nan and inf are not valid JSON numbers: null
static std::string JsonNumber(const AVSValue& v)
{
  if (!std::isfinite(v.AsFloat()))
    return "null";
  return v.IsFloatfStrict() ? float_to_string(v.AsFloatf()) : double_to_string(v.AsFloat());
}

const char* ScriptEnvironment::GetFilterProps()
{
  std::string json = "[\n";
  bool first = true;
  for (const auto& kv : FilterPropMap) {
    for (const auto& entry : kv.second) {
      if (!first) json += ",\n";
      first = false;
      json += "  {\"filter\":" + JsonString(kv.first.c_str()) + ",\"key\":" + JsonString(entry.key.c_str());
      if (!entry.param_name.empty()) {
        json += ",\"when_param\":" + JsonString(entry.param_name.c_str()) + ",\"when_value\":";
        // param_match can be a scalar or an alias array
        auto serializeScalar = [&](const AVSValue& v) -> std::string {
          if (v.IsString()) return JsonString(v.AsString());
          if (v.IsInt())    return std::to_string(v.AsLong());
          if (v.IsFloat())  return JsonNumber(v);
          if (v.IsBool())   return v.AsBool() ? "true" : "false";
          return "null";
        };
        if (entry.param_match.IsArray()) {
          json += "[";
          for (int j = 0; j < entry.param_match.ArraySize(); ++j) {
            if (j > 0) json += ",";
            json += serializeScalar(entry.param_match[j]);
          }
          json += "]";
        } else {
          json += serializeScalar(entry.param_match);
        }
      }
      json += ",";
      if (entry.value.IsFunction()) {
        json += "\"type\":\"function\",\"value\":null";
      } else if (entry.value.IsInt()) {
        json += "\"type\":\"int\",\"value\":" + std::to_string(entry.value.AsLong());
      } else if (entry.value.IsBool()) {
        // bool values are converted to int at registration; this branch is a safety net
        json += "\"type\":\"int\",\"value\":" + std::to_string(entry.value.AsBool() ? 1 : 0);
      } else if (entry.value.IsFloat()) {
        json += "\"type\":\"float\",\"value\":" + JsonNumber(entry.value);
      } else if (entry.value.IsString()) {
        json += "\"type\":\"string\",\"value\":" + JsonString(entry.value.AsString());
      } else if (!entry.value.Defined()) {
        json += "\"type\":\"capture\",\"value\":null"; // undefined(): capture from named call arg
      } else {
        json += "\"type\":\"unknown\",\"value\":null";
      }
      json += ",\"mode\":" + std::to_string(entry.mode) + "}";
    }
  }
  json += "\n]";
  return threadEnv->SaveString(json.c_str(), (int)json.size());
}

MtMode ScriptEnvironment::GetFilterMTMode(const Function* filter, bool* is_forced) const
{
  assert(NULL != filter);
  if (filter->name == nullptr) { // no named function
    *is_forced = false;
    return DefaultMtMode;
  }

  assert(NULL != filter->name);
  assert(NULL != filter->canon_name);

  auto it = MtMap.find(NormalizeString(filter->canon_name));
  if (it != MtMap.end())
  {
    *is_forced = it->second.second == MtWeight::MT_WEIGHT_2_USERFORCE;
    return it->second.first;
  }

  it = MtMap.find(NormalizeString(filter->name));
  if (it != MtMap.end())
  {
    *is_forced = it->second.second == MtWeight::MT_WEIGHT_2_USERFORCE;
    return it->second.first;
  }

  *is_forced = false;
  return DefaultMtMode;
}

/* This function adds information about builtin functions into global variables.
 * External utilities (like AvsPmod) can parse these variables and use them
 * to learn about supported functions and their syntax.
 */
void ScriptEnvironment::ExportBuiltinFilters()
{
  std::string FunctionList;
  FunctionList.reserve(512);
  const size_t NumFunctionArrays = sizeof(builtin_functions) / sizeof(builtin_functions[0]);
  for (size_t i = 0; i < NumFunctionArrays; ++i)
  {
    for (const AVSFunction* f = builtin_functions[i]; !f->empty(); ++f)
    {
      // This builds the $InternalFunctions$ variable, which is a list of space-delimited
      // function names. Utilities can learn the names of the builtin function from this.
      FunctionList.append(f->name);
      FunctionList.push_back(' ');

      // For each supported function, a global variable is added with <param_var_name> as the name,
      // and the list of parameters to that function as the value.
      std::string param_var_name;
      param_var_name.reserve(128);
      param_var_name.append("$Plugin!");
      param_var_name.append(f->name);
      param_var_name.append("!Param$");
      threadEnv->SetGlobalVar(threadEnv->SaveString(param_var_name.c_str(), (int)param_var_name.size()), AVSValue(f->param_types));
    }
  }

  // Save $InternalFunctions$
  threadEnv->SetGlobalVar("$InternalFunctions$", AVSValue(threadEnv->SaveString(FunctionList.c_str(), (int)FunctionList.size())));
}

size_t  ScriptEnvironment::GetEnvProperty(AvsEnvProperty prop)
{
  switch (prop)
  {
  case AEP_NUM_DEVICES:
    return Devices->GetNumDevices();
  case AEP_FRAME_ALIGN:
    return frame_align;
  case AEP_PLANE_ALIGN:
    return plane_align;
  case AEP_FILTERCHAIN_THREADS:
    return nMaxFilterInstances;
  case AEP_PHYSICAL_CPUS:
    return GetNumPhysicalCPUs();
  case AEP_CACHESIZE_L2:
    return cache_size_L2;
  case AEP_LOGICAL_CPUS:
    return std::thread::hardware_concurrency();
  case AEP_THREAD_ID:
    return 0;
  case AEP_THREADPOOL_THREADS:
    return thread_pool->NumThreads();
  case AEP_VERSION:
#ifdef RELEASE_TARBALL
    return 0;
#else
    return AVS_SEQREV;
#endif
  case AEP_HOST_SYSTEM_ENDIANNESS:
    return (uintptr_t)AVS_ENDIANNESS;
  case AEP_INTERFACE_VERSION:
    return AVISYNTH_INTERFACE_VERSION;
  case AEP_INTERFACE_BUGFIX:
    return AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION;
  default:
    this->ThrowError("Invalid property request.");
    return std::numeric_limits<size_t>::max();
  }

  assert(0);
}

bool ScriptEnvironment::LoadPlugin(const char* filePath, bool throwOnError, AVSValue *result)
{
  // Autoload needed to ensure that manual LoadPlugin() calls always override autoloaded plugins.
  // For that, autoloading must happen before any LoadPlugin(), so we force an
  // autoload operation before any LoadPlugin().
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);

  this->AutoloadPlugins();
  return plugin_manager->LoadPlugin(filePath, throwOnError, result);
}

void ScriptEnvironment::AddAutoloadDir(const char* dirPath, bool toFront)
{
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
  plugin_manager->AddAutoloadDir(dirPath, toFront);
}

void ScriptEnvironment::ClearAutoloadDirs()
{
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
  plugin_manager->ClearAutoloadDirs();
}

char* ScriptEnvironment::ListAutoloadDirs()
{
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);

  std::string str = plugin_manager->ListAutoloadDirs();
  return threadEnv->SaveString(str.c_str(), (int)str.size());
}

char* ScriptEnvironment::ListAutoloadedFunctions()
{
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);

  std::string str = plugin_manager->ListAutoloadedFunctions();
  return threadEnv->SaveString(str.c_str(), (int)str.size());
}

void ScriptEnvironment::AutoloadPlugins()
{
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
  plugin_manager->AutoloadPlugins();
}

int ScriptEnvironment::SetMemoryMax(int mem) {

  Device* cpuDevice = Devices->GetCPUDevice();
  if (mem > 0)  /* If mem is zero, we should just return current setting */
    cpuDevice->memory_max = ConstrainMemoryRequest(mem * 1048576ull);

  return (int)(cpuDevice->memory_max / 1048576ull);
}

int ScriptEnvironment::SetWorkingDir(const char* newdir) {
  return SetCurrentDirectory(newdir) ? 0 : 1;
}

void ScriptEnvironment::CheckVersion(int version) {
  if (version > AVISYNTH_INTERFACE_VERSION)
    ThrowError("Plugin was designed for a later version of Avisynth (%d)", version);
}

int ScriptEnvironment::GetCPUFlags() { return cpuFlagsEx & 0xFFFFFFFF; }
int64_t ScriptEnvironment::GetCPUFlagsEx() { return cpuFlagsEx; }

void ScriptEnvironment::AddFunction(const char* name, const char* params, ApplyFunc apply, void* user_data) {
  this->AddFunction(name, params, apply, user_data, NULL);
}

// called from IScriptEnvironment_Avs25
void ScriptEnvironment::AddFunction25(const char* name, const char* params, ApplyFunc apply, void* user_data) {
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
  plugin_manager->AddFunction(name, params, apply, user_data, NULL, true, false);
}

// called from IScriptEnvironment_AvsPreV11C
void ScriptEnvironment::AddFunctionPreV11C(const char* name, const char* params, ApplyFunc apply, void* user_data) {
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
  plugin_manager->AddFunction(name, params, apply, user_data, NULL, false, true);
}

void ScriptEnvironment::AddFunction(const char* name, const char* params, ApplyFunc apply, void* user_data, const char *exportVar) {
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
  plugin_manager->AddFunction(name, params, apply, user_data, exportVar, false, false);
}

VideoFrame* ScriptEnvironment::AllocateFrame(size_t vfb_size, size_t margin, Device* device)
{
  if (vfb_size > (size_t)std::numeric_limits<int>::max())
  {
    throw AvisynthError(threadEnv->Sprintf("Requested buffer size of %zu is too large", vfb_size));
  }

  VFBStorage* vfb = NULL;
  try
  {
    vfb = new VFBStorage((int)vfb_size, (int)margin, device);
  }
  catch(const std::bad_alloc&)
  {
    return NULL;
  }

  VideoFrame *new_frame = NULL;
  try
  {
    new_frame = new VideoFrame(vfb, new AVSMap(), 0, 0, 0, 0, VideoInfo::CS_UNKNOWN);
  }
  catch(const std::bad_alloc&)
  {
    delete vfb;
    return NULL;
  }

  device->memory_used += vfb_size;
#ifdef AVS_CACHE_EXPERIMENT
  g_mem_allocs++;
  {
    const unsigned long long used = device->memory_used.load();
    unsigned long long peak = g_mem_peak.load();
    while (used > peak && !g_mem_peak.compare_exchange_weak(peak, used)) {}
  }
#endif
  vfb->Attach(threadEnv->GetCurrentGraphNode());

  // automatically inserts keys if they not exist!
  // no locking here, calling method have done it already
  FrameRegistry2[vfb_size][vfb].push_back(DebugTimestampedFrame(new_frame));

  //_RPT1(0, "ScriptEnvironment::AllocateFrame %zu frame=%p vfb=%p %" PRIu64 "\n", vfb_size, newFrame, newFrame->vfb, memory_used);

  return new_frame;
}

#ifdef _DEBUG

static void DebugOut(char* s)
{
#ifdef AVS_POSIX
  fputs(s, stderr);
#else
  _RPT0(0, s);
#endif
}

void ScriptEnvironment::ListFrameRegistry(size_t min_size, size_t max_size, bool someframes)
{
  char buf[1024];
  //#define FULL_LIST_OF_VFBs
  //#define LIST_ALSO_SOME_FRAMES
  int size1 = 0;
  int size2 = 0;
  int size3 = 0;
  snprintf(buf, 1023, "******** %p <= FrameRegistry2 Address. Buffer list for size between %7zu and %7zu\n", &FrameRegistry2, min_size, max_size);
  DebugOut(buf);
  snprintf(buf, 1023, ">> IterateLevel #1: Different vfb sizes: FrameRegistry2.size=%zu \n", FrameRegistry2.size());
  DebugOut(buf);
  size_t total_vfb_size = 0;
  auto t_end = std::chrono::high_resolution_clock::now();

  // list to debugview: all frames up-to vfb_size size
  for (FrameRegistryType2::iterator it = FrameRegistry2.lower_bound(min_size), end_it = FrameRegistry2.upper_bound(max_size);
    it != end_it;
    ++it)
  {
    size1++;
    _RPT3(0, ">>>> IterateLevel #2 [%3d]: Vfb count for size %7zu is %7zu\n", size1, it->first, it->second.size());
    for (auto &it2: it->second)
    {
      size2++;
      VFBStorage* vfb = static_cast<VFBStorage*>(it2.first);
      total_vfb_size += vfb->GetDataSize();
      size_t inner_frame_count_size = it2.second.size();
#ifdef ALTERNATIVE_VFB_TIMESTAMP
      snprintf(buf, 1023, ">>>> IterateLevel #3 %5zu frames in [%3d,%5d] --> vfb=%p vfb_refcount=%3ld vfb_timestamp=%" PRId64 " seqNum=%d\n", inner_frame_count_size, size1, size2, vfb, vfb->refcount, vfb->last_freed_timestamp.load(), vfb->GetSequenceNumber());
#else
      snprintf(buf, 1023, ">>>> IterateLevel #3 %5zu frames in [%3d,%5d] --> vfb=%p vfb_refcount=%3ld seqNum=%d\n", inner_frame_count_size, size1, size2, vfb, vfb->refcount, vfb->GetSequenceNumber());
#endif
      DebugOut(buf);
      // iterate the frame list of this vfb
      int inner_frame_count = 0;
      int inner_frame_count_for_frame_refcount_nonzero = 0;
      for (auto &it3: it2.second)
      {
        size3++;
        inner_frame_count++;
#ifdef _DEBUG
        VideoFrame* frame = it3.frame;
        std::chrono::time_point<std::chrono::high_resolution_clock> frame_entry_timestamp = it3.timestamp;
#else
        VideoFrame* frame = it3;
#endif
        if (0 != frame->refcount)
          inner_frame_count_for_frame_refcount_nonzero++;
        if (someframes)
        {
          std::chrono::duration<double> elapsed_seconds = t_end - frame_entry_timestamp;
          if (inner_frame_count <= 4) // list only the first 2. There can be even many thousand of frames!
          {
            // log only if frame creation timestamp is too old!
            // e.g. 100 secs, it must be a stuck frame (but can also be a valid static frame from ColorBars)
            // if (elapsed_seconds.count() > 100.0f && frame->refcount > 0)
            //if (frame->refcount > 0)
            {
              snprintf(buf, 1023, "  >> Frame#%6d: vfb=%p frame=%p frame_refcount=%3ld T=%f ago\n", inner_frame_count, vfb, frame, frame->refcount, elapsed_seconds.count());
              DebugOut(buf);
            }
          }
          else if (inner_frame_count == inner_frame_count_size - 1)
          {
            // log the last one
            if (frame->refcount > 0)
            {
              snprintf(buf, 1023, "  ...Frame#%6d: vfb=%p frame=%p frame_refcount=%3ld \n", inner_frame_count, vfb, frame, frame->refcount);
              DebugOut(buf);
            }
            _RPT2(0, "  == TOTAL of %d frames. Number of nonzero refcount=%d \n", inner_frame_count, inner_frame_count_for_frame_refcount_nonzero);
          }
          if (0 == vfb->refcount && 0 != frame->refcount)
          {
            snprintf(buf, 1023, "  ########## VFB=0 FRAME!=0 ####### VFB: %p Frame:%p frame_refcount=%3ld \n", vfb, frame, frame->refcount);
            DebugOut(buf);
          }
        }
      }
      // After the inner loop, always print summary:
      snprintf(buf, 1023, "  == TOTAL of %d frames. nonzero refcount=%d \n",
        inner_frame_count, inner_frame_count_for_frame_refcount_nonzero);
      DebugOut(buf);
    }
  }
  snprintf(buf, 1023, ">> >> >> array sizes %d %d %d Total VFB size=%zu\n", size1, size2, size3, total_vfb_size);
  DebugOut(buf);
  snprintf(buf, 1023, "  ----------------------------\n");
  DebugOut(buf);
}
#endif

#ifndef ALTERNATIVE_VFB_TIMESTAMP
VideoFrame* ScriptEnvironment::GetFrameFromRegistry(size_t vfb_size, Device* device)
{
#ifdef _DEBUG
  std::chrono::time_point<std::chrono::high_resolution_clock> t_start, t_end; // std::chrono::time_point<std::chrono::system_clock> t_start, t_end;
  t_start = std::chrono::high_resolution_clock::now();
#endif

  // FrameRegistry2 is like: map<key1, map<key2, vector<VideoFrame *>> >
  // typedef std::vector<VideoFrame*> VideoFrameArrayType;
  // typedef std::map<VideoFrameBuffer *, VideoFrameArrayType> FrameBufferRegistryType;
  // typedef std::map<size_t, FrameBufferRegistryType> FrameRegistryType2;
  // [vfb_size = 10000][vfb = 0x111111111] [frame = 0x129837192(,timestamp=xxx)]
  //                                       [frame = 0x012312122(,timestamp=xxx)]
  //                                       [frame = 0x232323232(,timestamp=xxx)]
  //                   [vfb = 0x222222222] [frame = 0x333333333(,timestamp=xxx)]
  //                                       [frame = 0x444444444(,timestamp=xxx)]
  // Which is better?
  // - found exact vfb_size or
  // - allow reusing existing vfb's with size up to size_to_find*1.5 THIS ONE!
  // - allow to occupy any buffer that is bigger than the requested size
  //for (FrameRegistryType2::iterator it = FrameRegistry2.lower_bound(vfb_size), end_it = FrameRegistry2.upper_bound(vfb_size); // exact! no-go. special service clips can fragment it
  //for (FrameRegistryType2::iterator it = FrameRegistry2.lower_bound(vfb_size), end_it = FrameRegistry2.end(); // vfb_size or bigger, so a 100K size would claim a 1.5M space.
  for (FrameRegistryType2::iterator it = FrameRegistry2.lower_bound(vfb_size), end_it = FrameRegistry2.upper_bound(vfb_size * 3 / 2); // vfb_size or at most 1.5* bigger
    it != end_it;
    ++it)
  {
    for (auto &it2: it->second)
    {
      VFBStorage *vfb = static_cast<VFBStorage*>(it2.first); // same for all map content, the key is vfb pointer
      if (device == vfb->device && 0 == vfb->refcount) // vfb device and refcount check
      {
        size_t videoFrameListSize = it2.second.size();
        // size is more than one if SubFrame was used to create a new frame
        VideoFrame *frame_found;
        bool found = false;
        for (VideoFrameArrayType::iterator it3 = it2.second.begin(), end_it3 = it2.second.end();
          it3 != end_it3;
          /* ++it3 not here, because of the delete */)
        {
          VideoFrame *frame = it3->frame;

          // sanity check if its refcount is zero
          // because when a vfb is free (refcount==0) then all its parent frames should also be free
          assert(0 == frame->refcount);

          // Note: Release() does not free 'properties'; FrameRegistry is the sole owner.
          // An Avisynth 2.5 filter ("baked code" in ancient avisynth.h) can set refcount
          // to zero without freeing extra frame data, so nullptr is not guaranteed here.
          // Clear content now to promptly free any large strings/arrays.
          if (frame->properties != nullptr)
            frame->properties->clear();

          if (!found)
          {
            InterlockedIncrement(&(frame->vfb->refcount)); // same as &(vfb->refcount)
            vfb->free_count = 0; // reset free count
            vfb->Attach(threadEnv->GetCurrentGraphNode());
#ifdef _DEBUG
            char buf[256];
            t_end = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> elapsed_seconds = t_end - t_start;
            snprintf(buf, 255, "ScriptEnvironment::GetNewFrame NEW METHOD EXACT hit! VideoFrameListSize=%7zu GotSize=%7zu FrReg.Size=%6zu vfb=%p frame=%p SeekTime:%f\n", videoFrameListSize, vfb_size, FrameRegistry2.size(), vfb, frame, elapsed_seconds.count());
            _RPT0(0, buf);
            _RPT5(0, "                                          frame %p RowSize=%d Height=%d Pitch=%d Offset=%d\n", frame, frame->GetRowSize(), frame->GetHeight(), frame->GetPitch(), frame->GetOffset());
#endif
            // properties was cleared above; create the AVSMap shell only if somehow null
            if (frame->properties == nullptr)
              frame->properties = new AVSMap();
            // only 1 frame in list -> no delete
            if (videoFrameListSize <= 1)
            {
              _RPT1(0, "ScriptEnvironment::GetNewFrame returning frame. VideoFrameListSize was 1\n", videoFrameListSize);
#ifdef _DEBUG
              it3->timestamp = std::chrono::high_resolution_clock::now(); // refresh timestamp!
#endif
              return frame; // return immediately
            }
            // more than X: just registered the frame found, and erase all other frames from list plus delete frame objects also
            frame_found = frame;
            found = true;
            ++it3;
          }
          else {
            // if the first frame to this vfb was already found, then we free all others and delete it from the list
            // Benefit: no 4-5k frame list count per a single vfb.
            //_RPT4(0, "ScriptEnvironment::GetNewFrame Delete one frame %p RowSize=%d Height=%d Pitch=%d Offset=%d\n", frame, frame->GetRowSize(), frame->GetHeight(), frame->GetPitch(), frame->GetOffset());
            delete frame;
            ++it3;
          }
        } // for it3
        if (found)
        {
          _RPT1(0, "ScriptEnvironment::GetNewFrame returning frame_found. clearing frames. List count: it2->second.size(): %7zu \n", it2.second.size());
          it2.second.clear();
          it2.second.reserve(16); // initial capacity set to 16, avoid reallocation when 1st, 2nd, etc.. elements pushed later (possible speedup)
          it2.second.push_back(DebugTimestampedFrame(frame_found)); // keep only the first
#ifdef _DEBUG
          //ListFrameRegistry(vfb_size, vfb_size, true); // for chasing stuck frames
          //ListFrameRegistry(0, vfb_size, true); // for chasing stuck frames
#endif
          return frame_found;
        }
      }
    } // for it2
  } // for it
  _RPT3(0, "ScriptEnvironment::GetNewFrame, no free entry in FrameRegistry. Requested vfb size=%zu memused=%" PRIu64 " memmax=%" PRIu64 "\n", vfb_size, device->memory_used.load(), device->memory_max);

#ifdef _DEBUG
  //ListFrameRegistry(vfb_size, vfb_size, true); // for chasing stuck frames
  //ListFrameRegistry(0, vfb_size, true); // for chasing stuck frames
#endif

  return NULL;
}
#else

// A newer method which returns the most recently freed vfb
VideoFrame* ScriptEnvironment::GetFrameFromRegistry(size_t vfb_size, Device* device)
{
#ifdef _DEBUG
  std::chrono::time_point<std::chrono::high_resolution_clock> t_start, t_end;
  t_start = std::chrono::high_resolution_clock::now();
#endif

  for (FrameRegistryType2::iterator it = FrameRegistry2.lower_bound(vfb_size), end_it = FrameRegistry2.upper_bound(vfb_size * 3 / 2);
    it != end_it;
    ++it)
  {
    // Find VFB with _highest_ last_freed_timestamp (most recently freed)
    VFBStorage* best_vfb = nullptr;
    int64_t best_timestamp = -1;
    FrameBufferRegistryType::iterator best_it2 = it->second.end();

    // FIXME: size of frame registry? - Here we do always full scan.
    // Unlike the old method which returns first free.
    for (auto it2 = it->second.begin(); it2 != it->second.end(); ++it2)
    {
      VFBStorage* vfb = static_cast<VFBStorage*>(it2->first);
      if (device == vfb->device && 0 == vfb->refcount)
      {
        int64_t timestamp = vfb->last_freed_timestamp.load();
        if (timestamp > best_timestamp)
        {
          best_timestamp = timestamp;
          best_vfb = vfb;
          best_it2 = it2;
        }
      }

    }

    if (best_vfb != nullptr)
    {
      auto& it2 = best_it2;
      VFBStorage* vfb = best_vfb;

      // Process the most recently freed VFB (LRU strategy for better cache locality)
      // This new version is likely better because it prefers recently-used memory
      // (better cache performance), while the old version just grabs the first available match.
      size_t videoFrameListSize = it2->second.size();
      VideoFrame* frame_found = nullptr;
      bool found = false;

      for (VideoFrameArrayType::iterator it3 = it2->second.begin(), end_it3 = it2->second.end();
        it3 != end_it3;
        /* ++it3 not here, because of the delete */)
      {
        VideoFrame* frame = it3->frame;
        assert(0 == frame->refcount);

        // Clear content now to promptly free any large strings/arrays.
        if (frame->properties != nullptr)
          frame->properties->clear();

        if (!found)
        {
          InterlockedIncrement(&(frame->vfb->refcount));
          vfb->free_count = 0;
          vfb->Attach(threadEnv->GetCurrentGraphNode());

#ifdef _DEBUG
          char buf[256];
          t_end = std::chrono::high_resolution_clock::now();
          std::chrono::duration<double> elapsed_seconds = t_end - t_start;
          snprintf(buf, 255, "ScriptEnvironment::GetNewFrame NEW METHOD EXACT hit! VideoFrameListSize=%7zu GotSize=%7zu FrReg.Size=%6zu vfb=%p frame=%p timestamp=%" PRId64 " SeqNum=%d SeekTime:%f\n", videoFrameListSize, vfb_size, FrameRegistry2.size(), vfb, frame, vfb->last_freed_timestamp.load(), vfb->GetSequenceNumber(), elapsed_seconds.count());
          _RPT0(0, buf);
#endif

          // properties was cleared above; create the AVSMap shell only if somehow null
          if (frame->properties == nullptr)
            frame->properties = new AVSMap();
          frame_found = frame;
          found = true;

#ifdef _DEBUG
          it3->timestamp = std::chrono::high_resolution_clock::now();
#endif
          ++it3;
        }
        else {
          delete frame; // ~VideoFrame()/DESTRUCTOR() deletes frame->properties
          ++it3;
        }
      } // for it3

      if (found)
      {
        _RPT2(0, "ScriptEnvironment::GetNewFrame returning frame_found. clearing frames. List count: %7zu timestamp=%" PRId64 " SeqNum=%d\n", it2->second.size(), vfb->last_freed_timestamp.load(), vfb->GetSequenceNumber());
        it2->second.clear();
        it2->second.reserve(16);
        it2->second.push_back(DebugTimestampedFrame(frame_found));

#ifdef _DEBUG
        ListFrameRegistry(vfb_size, vfb_size, true);
        ListFrameRegistry(0, vfb_size, true);
#endif
        return frame_found;
      }
    }
  } // for it

  _RPT3(0, "ScriptEnvironment::GetNewFrame, no free entry in FrameRegistry. Requested vfb size=%zu memused=%" PRIu64 " memmax=%" PRIu64 "\n", vfb_size, device->memory_used.load(), device->memory_max);
#ifdef _DEBUG
  ListFrameRegistry(vfb_size, vfb_size, true);
  ListFrameRegistry(0, vfb_size, true);
#endif
  return NULL;
}
#endif

VideoFrame* ScriptEnvironment::GetNewFrame(size_t vfb_size, size_t margin, Device* device)
{
  std::unique_lock<std::recursive_mutex> env_lock(memory_mutex);

  // prevent fragmentation of vfb buffer list many different small-sized vfb's
  if (vfb_size < 64) vfb_size = 64;
  else if (vfb_size < 256) vfb_size = 256;
  else if (vfb_size < 512) vfb_size = 512;
  else if (vfb_size < 1024) vfb_size = 1024;
  else if (vfb_size < 2048) vfb_size = 2048;
  else if (vfb_size < 4096) vfb_size = 4096;

  /* -----------------------------------------------------------
   *   Try to return an unused but already allocated instance
   * -----------------------------------------------------------
   */
  VideoFrame* frame = GetFrameFromRegistry(vfb_size, device);
  if (frame != NULL)
    return frame;

  /* -----------------------------------------------------------
     *   No unused instance was found, try to allocate a new one
   * -----------------------------------------------------------
   */
  // Before 3.7.7 a 15% reserve (allocation stopped at 85% of SetMemoryMax) while cache growth was
  // allowed up to the limit: a cycle in between grew and was cut back on every round. One mark now,
  // the same as the cache growth budget (AvsCache::PressureMark).
  if (device->memory_used + vfb_size < device->memory_max * AvsCache::PressureMark()) {
    frame = AllocateFrame(vfb_size, margin, device);
  }
  if (frame != NULL)
    return frame;

#ifdef _DEBUG
  // #define LIST_CACHES
  // list all cache_entries
#ifdef LIST_CACHES
  int cache_counter = 0;
  for (auto &cit: CacheRegistry)
  {
    cache_counter++;
    AvsCache* cache = cit;
    int cache_size = cache->SetCacheHints(CACHE_GET_SIZE, 0);
    _RPT4(0, "  cache#%d cache_ptr=%p cache_size=%d \n", cache_counter, (void*)cache, cache_size); // let's see what's in the cache
  }
#endif
#endif

  /* -----------------------------------------------------------
  * Couldn't allocate, shrink cache and get more unused frames
  * -----------------------------------------------------------
  */
  const int shrinkcount = ShrinkCache(device, vfb_size);

  /* -----------------------------------------------------------
  *   Try to return an unused frame again: a buffer just released
  *   by the shrunk caches is reused before anything is freed
  * -----------------------------------------------------------
  */
  frame = GetFrameFromRegistry(vfb_size, device);

  /* -----------------------------------------------------------
  *   Then free the other unused buffers (any size) to get back
  *   under the memory limit. Freeing first would also delete the
  *   buffers of the requested size, and we would allocate a new one.
  * -----------------------------------------------------------
  */
  if (shrinkcount != 0)
    FreeUnusedFrameBuffers(device);

  if (frame != NULL)
    return frame;

  /* -----------------------------------------------------------
  *   Try to allocate again
  * -----------------------------------------------------------
  */
  frame = AllocateFrame(vfb_size, margin, device);
  if (frame != NULL)
    return frame;

  OneTimeLogTicket ticket(LOGTICKET_W1100);
  LogMsgOnce(ticket, LOGLEVEL_WARNING, "Memory reallocation occurs. This will probably degrade performance. You can try increasing the limit using SetMemoryMax().");

  /* -----------------------------------------------------------
   * No frame found, free all the unused frames!!!
   * -----------------------------------------------------------
   */
  _RPT1(0, "Allocate failed. GC start memory_used=%" PRIu64 "\n", device->memory_used.load());
  // unfortunately if we reach here, only 0 or 1 vfbs or frames can be freed, from lower vfb sizes
  // usually it's not enough
  // yet it is true that it's meaningful only to free up smaller vfb sizes here
  for (FrameRegistryType2::iterator it = FrameRegistry2.begin(), end_it = FrameRegistry2.upper_bound(vfb_size);
    it != end_it;
    ++it)
  {
    for (FrameBufferRegistryType::iterator it2 = (it->second).begin(), end_it2 = (it->second).end();
      it2 != end_it2;
      /*++it2: not here: may delete iterator position */)
    {
      VFBStorage *vfb = static_cast<VFBStorage*>(it2->first);
      if (device == vfb->device && 0 == vfb->refcount) // vfb refcount check
      {
        vfb->device->memory_used -= vfb->GetDataSize(); // frame->vfb->GetDataSize();
#ifdef AVS_CACHE_EXPERIMENT
        g_mem_frees++;
#endif
        delete vfb;
        for (auto &it3: it2->second)
        {
          VideoFrame *currentframe = it3.frame;
          assert(0 == currentframe->refcount);
          delete currentframe;
        }
        // delete array belonging to this vfb in one step
        it2->second.clear(); // clear frame list
        it2 = (it->second).erase(it2); // clear current vfb
      }
      else ++it2;
    }
  }
  _RPT1(0, "End of garbage collection A memused=%" PRIu64 "\n", device->memory_used.load());
#if 0
  static int counter = 0;
  char buf[200]; sprintf(buf, "Re allocation %d\r\n", counter++);
  OutputDebugStringA(buf);
#endif
  /* -----------------------------------------------------------
   *   Try to allocate again
   * -----------------------------------------------------------
   */
  frame = AllocateFrame(vfb_size, margin, device);
  if ( frame != NULL)
    return frame;


  /* -----------------------------------------------------------
   *   Oh boy...
   * -----------------------------------------------------------
   */

   // See if we could benefit from 64-bit Avisynth
  if (sizeof(void*) == 4 && device == Devices->GetCPUDevice())
  {
#ifdef AVS_WINDOWS
    // Get system memory information
    MEMORYSTATUSEX memstatus;
    memstatus.dwLength = sizeof(memstatus);
    GlobalMemoryStatusEx(&memstatus);

    BOOL using_wow64;
    if (IsWow64Process(GetCurrentProcess(), &using_wow64)     // if running 32-bits on a 64-bit OS
      && (memstatus.ullAvailPhys > 1024ull * 1024 * 1024))    // if at least 1GB of system memory is still free
    {
      OneTimeLogTicket ticket(LOGTICKET_W1007);
      LogMsgOnce(ticket, LOGLEVEL_INFO, "We have run out of memory, but your system still has some free RAM left. You might benefit from a 64-bit build of Avisynth+.");
    }
#endif
  }

  ThrowError("Could not allocate video frame. Out of memory. memory_max = %" PRIu64 ", memory_used = %" PRIu64 " Request=%zu", device->memory_max, device->memory_used.load(), vfb_size);
  return NULL;
}

// Takes one slot from caches on 'device', least recently used caches first (registry order), until
// the released frames cover 'request' (bytes). A cache keeps the slots that served hits lately
// (AvsCache::GetPressureFloor): below its working set every frame would be computed again, so when
// all caches are at their floor nothing is taken and memory goes over SetMemoryMax (a soft limit:
// the frames in flight of a temporal filter chain may need more). Taking one slot from every cache
// for every allocation (before 3.7.7) shed dozens of frames per request and made the caches
// thrash. Released frames go back to the frame registry; returns the number of caches shrunk.
// FreeUnusedFrameBuffers frees the unused buffers afterwards.
int ScriptEnvironment::ShrinkCache(Device *device, size_t request)
{
  /* -----------------------------------------------------------
  *   Shrink cache to keep memory limit
  * -----------------------------------------------------------
  */
  int shrinkcount = 0;
  size_t released = 0;

  for (AvsCache* cache : CacheRegistry)
  {
    // Oh darn. We'd need more memory than we are allowed to use.
    // Let's reduce the amount of caching.

    // We try to shrink least recently used caches first.

    if (cache->GetDevice() != device) {
      continue;
    }
    int cache_size = cache->SetCacheHints(CACHE_GET_SIZE, 0);
    // slots that served hits lately stay: below the working set every frame would be computed again
    if (cache_size > cache->GetPressureFloor())
    {
      _RPT2(0, "ScriptEnvironment::EnsureMemoryLimit shrink cache. cache=%p new size=%d\n", (void*)cache, cache_size - 1);
      cache->SetCacheHints(CACHE_SET_MAX_CAPACITY, cache_size - 1);
      shrinkcount++;
      released += cache->GetFrameBytes();
      if (released >= request)
        break;
    } // if
  } // for cit

  if (shrinkcount != 0)
  {
#ifdef AVS_CACHE_EXPERIMENT
    g_mem_shrinks++;
#endif
    OneTimeLogTicket ticket(LOGTICKET_W1003);
    LogMsgOnce(ticket, LOGLEVEL_WARNING, "Caches have been shrunk due to low memory limit. This will probably degrade performance. You can try increasing the limit using SetMemoryMax().");
  }
  return shrinkcount;
}

void ScriptEnvironment::FreeUnusedFrameBuffers(Device* device)
{
  /* -----------------------------------------------------------
  * Count up free_count and free if it exceeds the threshold
  * -----------------------------------------------------------
  */
  // Free up in one pass in FrameRegistry2
  {
    _RPT1(0, "EnsureMemoryLimit GC start: memused=%" PRIu64 "\n", device->memory_used.load());
    [[maybe_unused]] int freed_vfb_count = 0;
    [[maybe_unused]] int freed_frame_count = 0;
    [[maybe_unused]] int unfreed_frame_count = 0;
    for (auto &it: FrameRegistry2)
    {
      for (FrameBufferRegistryType::iterator it2 = (it.second).begin(), end_it2 = (it.second).end();
        it2 != end_it2;
        /*++it2: not here: may delete iterator position */)
      {
        VFBStorage *vfb = static_cast<VFBStorage*>(it2->first);
        // vfb device and refcount check and free count exceeds the threshold
        if (device == vfb->device && 0 == vfb->refcount && vfb->free_count++ >= device->free_thresh)
        {
#if 0
          static int counter = 0;
          char buf[200]; sprintf(buf, "Free frame !!! %d\r\n", counter++);
          OutputDebugStringA(buf);
#endif
          device->memory_used -= vfb->GetDataSize();
#ifdef _DEBUG
          VFBStorage *_vfb = vfb;
#endif
#ifdef AVS_CACHE_EXPERIMENT
          g_mem_frees++;
#endif
          delete vfb;
          ++freed_vfb_count;
          for (auto &it3: it2->second)
          {
            VideoFrame *frame = it3.frame;
            assert(0 == frame->refcount);
            if (0 == frame->refcount)
            {
              delete frame;
              ++freed_frame_count;
            }
            else {
              // there should not be such case: vfb.refcount=0 and frame.refcount!=0
              ++unfreed_frame_count;
#ifdef _DEBUG
              _RPT3(0, "  ?????? frame refcount error!!! _vfb=%p frame=%p framerefcount=%d \n", _vfb, frame, frame->refcount);
#endif
            }
          }
          // delete array belonging to this vfb in one step
          it2->second.clear(); // clear frame list
          it2 = (it.second).erase(it2); // clear vfb entry
        }
        else ++it2;
      }
    }
    _RPT4(0, "End of garbage collection B: freed_vfb=%d frame=%d unfreed=%d memused=%" PRIu64 "\n", freed_vfb_count, freed_frame_count, unfreed_frame_count, device->memory_used.load());
  }
}

// no alpha
PVideoFrame ScriptEnvironment::NewPlanarVideoFrame(int row_size, int height, int row_sizeUV, int heightUV, int align, bool U_first, int pixel_type, Device* device)
{
  return NewPlanarVideoFrame(row_size, height, row_sizeUV, heightUV, align, U_first, false /* no alpha */, pixel_type, device);
}

// with alpha support
PVideoFrame ScriptEnvironment::NewPlanarVideoFrame(int row_size, int height, int row_sizeUV, int heightUV, int align, bool U_first, bool alpha, int pixel_type, Device* device)
{
  if (align < 0)
  {
    align = -align;
    OneTimeLogTicket ticket(LOGTICKET_W1009);
    LogMsgOnce(ticket, LOGLEVEL_WARNING, "A filter is using forced frame alignment, a feature that is deprecated and disabled. The filter will likely behave erroneously.");
  }
  align = max(align, frame_align);

  int pitchUV;
  const int pitchY = AlignNumber(row_size, align);
  if (!PlanarChromaAlignmentState && (row_size == row_sizeUV*2) && (height == heightUV*2)) { // Meet old 2.5 series API expectations for YV12
    // Legacy alignment - pack Y as specified, pack UV half that
    pitchUV = (pitchY+1)>>1;  // UV plane, width = 1/2 byte per pixel - don't align UV planes seperately.
  }
  else {
    // Align planes separately
    pitchUV = AlignNumber(row_sizeUV, align);
  }

  // 64 bit calculation: int pitch * height could wrap for huge frames to a small size.
  // uint64_t: size_t is only 32 bit on x86 and would wrap as well.
  const uint64_t sizeY = AlignNumber((uint64_t)pitchY * height, (uint64_t)plane_align);
  const uint64_t sizeUV = AlignNumber((uint64_t)pitchUV * heightUV, (uint64_t)plane_align);
  const uint64_t size = sizeY + 2 * sizeUV + (alpha ? sizeY : 0);
  if (size > (uint64_t)std::numeric_limits<int>::max())
    throw AvisynthError(threadEnv->Sprintf("Requested buffer size of %" PRIu64 " is too large", size));

  VideoFrame *res = GetNewFrame((size_t)size, align - 1, device);

  int  offsetU, offsetV, offsetA;
  const int offsetY = (int)(AlignPointer(res->vfb->GetWritePtr(), align) - res->vfb->GetWritePtr()); // first line offset for proper alignment
  if (U_first) {
    offsetU = offsetY + (int)sizeY;
    offsetV = offsetY + (int)sizeY + (int)sizeUV;
    offsetA = alpha ? offsetV + (int)sizeUV : 0;
  } else {
    offsetV = offsetY + (int)sizeY;
    offsetU = offsetY + (int)sizeY + (int)sizeUV;
    offsetA = alpha ? offsetU + (int)sizeUV : 0;
  }

  res->offset = offsetY;
  res->pitch = pitchY;
  res->row_size = row_size;
  res->height = height;

  res->offsetU = offsetU;
  res->offsetV = offsetV;
  res->pitchUV = pitchUV;
  res->row_sizeUV = row_sizeUV;
  res->heightUV = heightUV;

  // alpha support
  res->offsetA = offsetA;
  res->row_sizeA = alpha ? row_size : 0;
  res->pitchA = alpha ? pitchY : 0;

  res->pixel_type = pixel_type;

  return PVideoFrame(res);
}

// Variant #1.no frame property source
PVideoFrame ScriptEnvironment::NewVideoFrameOnDevice(int row_size, int height, int align, int pixel_type, Device* device)
{
  if (align < 0)
  {
    align = -align;
    OneTimeLogTicket ticket(LOGTICKET_W1009);
    this->LogMsgOnce(ticket, LOGLEVEL_WARNING, "A filter is using forced frame alignment, a feature that is deprecated and disabled. The filter will likely behave erroneously.");
  }
  align = max(align, frame_align);

  const int pitch = AlignNumber(row_size, align);
  // 64 bit calculation: int pitch * height could wrap for huge frames to a small size.
  // uint64_t: size_t is only 32 bit on x86 and would wrap as well.
  const uint64_t size = (uint64_t)pitch * height;
  if (size > (uint64_t)std::numeric_limits<int>::max())
    throw AvisynthError(threadEnv->Sprintf("Requested buffer size of %" PRIu64 " is too large", size));

  VideoFrame *res = GetNewFrame((size_t)size, align - 1, device);

  const int offset = (int)(AlignPointer(res->vfb->GetWritePtr(), align) - res->vfb->GetWritePtr()); // first line offset for proper alignment

  res->offset = offset;
  res->pitch = pitch;
  res->row_size = row_size;
  res->height = height;

  res->offsetU = offset;
  res->offsetV = offset;
  res->pitchUV = 0;
  res->row_sizeUV = 0;
  res->heightUV = 0;

  // alpha support
  res->offsetA = 0;
  res->row_sizeA = 0;
  res->pitchA = 0;

  res->pixel_type = pixel_type;

  return PVideoFrame(res);
}

// Variant #1. with frame property source
PVideoFrame ScriptEnvironment::NewVideoFrameOnDevice(int row_size, int height, int align, int pixel_type, Device* device, const PVideoFrame* prop_src)
{
  PVideoFrame result = NewVideoFrameOnDevice(row_size, height, align, pixel_type, device);

  if (prop_src)
    copyFrameProps(*prop_src, result);

  return result;
}

// Variant #2. without frame property source
PVideoFrame ScriptEnvironment::NewVideoFrame(const VideoInfo& vi, const PDevice& device) {
  return NewVideoFrameOnDevice(vi, frame_align, (Device*)(void*)device);
}

// Variant #2. with frame property source
PVideoFrame ScriptEnvironment::NewVideoFrame(const VideoInfo& vi, const PDevice& device, const PVideoFrame* prop_src)
{
  PVideoFrame result = NewVideoFrame(vi, device);

  if (prop_src)
    copyFrameProps(*prop_src, result);

  return result;
}

// Variant #3. without frame property source
PVideoFrame ScriptEnvironment::NewVideoFrameOnDevice(const VideoInfo& vi, int align, Device* device) {
  // todo: high bit-depth: we have too many types now. Do we need really check?
  // Check requested pixel_type:
  switch (vi.pixel_type) {
    case VideoInfo::CS_BGR24:
    case VideoInfo::CS_BGR32:
    case VideoInfo::CS_YUY2:
    case VideoInfo::CS_Y8:
    case VideoInfo::CS_YV12:
    case VideoInfo::CS_YV16:
    case VideoInfo::CS_YV24:
    case VideoInfo::CS_YV411:
    case VideoInfo::CS_I420:
    // AVS16 do not reject when a filter requests it
        // planar YUV 10-32 bit
    case VideoInfo::CS_YUV420P10:
    case VideoInfo::CS_YUV422P10:
    case VideoInfo::CS_YUV444P10:
    case VideoInfo::CS_Y10:
    case VideoInfo::CS_YUV420P12:
    case VideoInfo::CS_YUV422P12:
    case VideoInfo::CS_YUV444P12:
    case VideoInfo::CS_Y12:
    case VideoInfo::CS_YUV420P14:
    case VideoInfo::CS_YUV422P14:
    case VideoInfo::CS_YUV444P14:
    case VideoInfo::CS_Y14:
    case VideoInfo::CS_YUV420P16:
    case VideoInfo::CS_YUV422P16:
    case VideoInfo::CS_YUV444P16:
    case VideoInfo::CS_Y16:
    case VideoInfo::CS_YUV420PS:
    case VideoInfo::CS_YUV422PS:
    case VideoInfo::CS_YUV444PS:
    case VideoInfo::CS_YS:
        // 16 bit/sample packed RGB
    case VideoInfo::CS_BGR48:
    case VideoInfo::CS_BGR64:
        // planar RGB
    case VideoInfo::CS_RGBP:
    case VideoInfo::CS_RGBP10:
    case VideoInfo::CS_RGBP12:
    case VideoInfo::CS_RGBP14:
    case VideoInfo::CS_RGBP16:
    case VideoInfo::CS_RGBPS:
        // planar RGBA
    case VideoInfo::CS_RGBAP:
    case VideoInfo::CS_RGBAP10:
    case VideoInfo::CS_RGBAP12:
    case VideoInfo::CS_RGBAP14:
    case VideoInfo::CS_RGBAP16:
    case VideoInfo::CS_RGBAPS:
        // planar YUVA 8-32 bit
    case VideoInfo::CS_YUVA420:
    case VideoInfo::CS_YUVA422:
    case VideoInfo::CS_YUVA444:
    case VideoInfo::CS_YUVA420P10:
    case VideoInfo::CS_YUVA422P10:
    case VideoInfo::CS_YUVA444P10:
    case VideoInfo::CS_YUVA420P12:
    case VideoInfo::CS_YUVA422P12:
    case VideoInfo::CS_YUVA444P12:
    case VideoInfo::CS_YUVA420P14:
    case VideoInfo::CS_YUVA422P14:
    case VideoInfo::CS_YUVA444P14:
    case VideoInfo::CS_YUVA420P16:
    case VideoInfo::CS_YUVA422P16:
    case VideoInfo::CS_YUVA444P16:
    case VideoInfo::CS_YUVA420PS:
    case VideoInfo::CS_YUVA422PS:
    case VideoInfo::CS_YUVA444PS:
        // planar 4:4:0
    case VideoInfo::CS_YUV440:
    case VideoInfo::CS_YUV440P10:
    case VideoInfo::CS_YUV440P12:
    case VideoInfo::CS_YUV440P14:
    case VideoInfo::CS_YUV440P16:
    case VideoInfo::CS_YUV440PS:
        // planar 4:4:0:A
    case VideoInfo::CS_YUVA440:
    case VideoInfo::CS_YUVA440P10:
    case VideoInfo::CS_YUVA440P12:
    case VideoInfo::CS_YUVA440P14:
    case VideoInfo::CS_YUVA440P16:
    case VideoInfo::CS_YUVA440PS:
        // planar 4:1:1
    case VideoInfo::CS_YUV411P10:
    case VideoInfo::CS_YUV411P12:
    case VideoInfo::CS_YUV411P14:
    case VideoInfo::CS_YUV411P16:
    case VideoInfo::CS_YUV411PS:
        // planar 4:1:1:A
    case VideoInfo::CS_YUVA411:
    case VideoInfo::CS_YUVA411P10:
    case VideoInfo::CS_YUVA411P12:
    case VideoInfo::CS_YUVA411P14:
    case VideoInfo::CS_YUVA411P16:
    case VideoInfo::CS_YUVA411PS:
        // planar 4:1:0
    case VideoInfo::CS_YUV410:
    case VideoInfo::CS_YUV410P10:
    case VideoInfo::CS_YUV410P12:
    case VideoInfo::CS_YUV410P14:
    case VideoInfo::CS_YUV410P16:
    case VideoInfo::CS_YUV410PS:
        // planar 4:1:0:A
    case VideoInfo::CS_YUVA410:
    case VideoInfo::CS_YUVA410P10:
    case VideoInfo::CS_YUVA410P12:
    case VideoInfo::CS_YUVA410P14:
    case VideoInfo::CS_YUVA410P16:
    case VideoInfo::CS_YUVA410PS:
        // Y+α 4:0:0:A
    case VideoInfo::CS_YA8:
    case VideoInfo::CS_YA10:
    case VideoInfo::CS_YA12:
    case VideoInfo::CS_YA14:
    case VideoInfo::CS_YA16:
    case VideoInfo::CS_YAS:
        // 16 bit float (half) samples, V15
    case VideoInfo::CS_YUV444PH:
    case VideoInfo::CS_YUV422PH:
    case VideoInfo::CS_YUV420PH:
    case VideoInfo::CS_YUV440PH:
    case VideoInfo::CS_YUV411PH:
    case VideoInfo::CS_YUV410PH:
    case VideoInfo::CS_YH:
    case VideoInfo::CS_RGBPH:
    case VideoInfo::CS_RGBAPH:
    case VideoInfo::CS_YUVA444PH:
    case VideoInfo::CS_YUVA422PH:
    case VideoInfo::CS_YUVA420PH:
    case VideoInfo::CS_YUVA440PH:
    case VideoInfo::CS_YUVA411PH:
    case VideoInfo::CS_YUVA410PH:
    case VideoInfo::CS_YAH:
        break;
    default:
      ThrowError("Filter Error: Filter attempted to create VideoFrame with invalid pixel_type.");
  }

  PVideoFrame retval;

  if (vi.IsPlanar() && (vi.NumComponents() > 1)) {
    if (vi.IsYA()) {
      // NumComponents == 2, special Y+A, 
      // no chroma plane: row_sizeUV/heightUV are passed as 0
      // => offsetU==offsetV==offsetA, U/V pointers are still valid, but since rowsize is 0
      // they will never be used (let's hope so).
      retval = NewPlanarVideoFrame(vi.RowSize(PLANAR_Y), vi.height, 0, 0, align, !vi.IsVPlaneFirst(), true /*alpha*/, vi.pixel_type, device);
    } else if (vi.IsYUV() || vi.IsYUVA()) {
      // Planar requires different math ;)
      const int xmod  = 1 << vi.GetPlaneWidthSubsampling(PLANAR_U);
      const int xmask = xmod - 1;
      if (vi.width & xmask)
        ThrowError("Filter Error: Attempted to request a planar frame that wasn't mod%d in width!", xmod);

      const int ymod  = 1 << vi.GetPlaneHeightSubsampling(PLANAR_U);
      const int ymask = ymod - 1;
      if (vi.height & ymask)
        ThrowError("Filter Error: Attempted to request a planar frame that wasn't mod%d in height!", ymod);

      const int heightUV = vi.height >> vi.GetPlaneHeightSubsampling(PLANAR_U);

      retval = NewPlanarVideoFrame(vi.RowSize(PLANAR_Y), vi.height, vi.RowSize(PLANAR_U), heightUV, align, !vi.IsVPlaneFirst(), vi.IsYUVA(), vi.pixel_type, device);
    } else {
      // plane order: G,B,R
      retval = NewPlanarVideoFrame(vi.RowSize(PLANAR_G), vi.height, vi.RowSize(PLANAR_G), vi.height, align, !vi.IsVPlaneFirst(), vi.IsPlanarRGBA(), vi.pixel_type, device);
    }
  }
  else {
    if ((vi.width&1)&&(vi.IsYUY2()))
      ThrowError("Filter Error: Attempted to request an YUY2 frame that wasn't mod2 in width.");

    retval= NewVideoFrameOnDevice(vi.RowSize(), vi.height, align, vi.pixel_type, device);
  }

  return retval;
}


// Variant #3. with frame property source
PVideoFrame ScriptEnvironment::NewVideoFrameOnDevice(const VideoInfo& vi, int align, Device* device, const PVideoFrame* prop_src)
{
  PVideoFrame result = NewVideoFrameOnDevice(vi, align, device);

  if (prop_src)
    copyFrameProps(*prop_src, result);

  return result;
}


bool ScriptEnvironment::MakeWritable(PVideoFrame* pvf) {
  const PVideoFrame& vf = *pvf;

  // If the frame is already writable, do nothing.
  if (vf->IsWritable())
    return false;

  // Otherwise, allocate a new frame (using NewVideoFrame) and
  // copy the data into it.  Then modify the passed PVideoFrame
  // to point to the new buffer.
  Device* device = vf->GetFrameBuffer()->device;
  PVideoFrame dst;

#ifdef ENABLE_CUDA
  if (device->device_type == DEV_TYPE_CUDA) {
    // copy whole frame
    dst = GetOnDeviceFrame(vf, device);
    CopyCUDAFrame(dst, vf, threadEnv.get());
  }
  else
#endif
  {
    const int row_size = vf->GetRowSize();
    const int height = vf->GetHeight();

    bool alpha = 0 != vf->GetPitch(PLANAR_A);
    if (vf->GetPitch(PLANAR_U) || alpha) {  // we have no videoinfo, so we assume that it is Planar if it has a U or (Y+)Alpha plane.
      const int row_sizeUV = vf->GetRowSize(PLANAR_U); // for Planar RGB this returns row_sizeUV which is the same for all planes; 0 for Y+Alpha (no chroma)
      const int heightUV = vf->GetHeight(PLANAR_U);
      dst = NewPlanarVideoFrame(row_size, height, row_sizeUV, heightUV, frame_align, false /* always V first on internal images */, alpha, vf->pixel_type, device);
    }
    else {
      dst = NewVideoFrameOnDevice(row_size, height, frame_align, vf->pixel_type, device);
    }

    BitBlt(dst->GetWritePtr(), dst->GetPitch(), vf->GetReadPtr(), vf->GetPitch(), row_size, height);
    // Blit More planes (pitch, rowsize and height should be 0, if none is present)
    BitBlt(dst->GetWritePtr(PLANAR_V), dst->GetPitch(PLANAR_V), vf->GetReadPtr(PLANAR_V),
      vf->GetPitch(PLANAR_V), vf->GetRowSize(PLANAR_V), vf->GetHeight(PLANAR_V));
    BitBlt(dst->GetWritePtr(PLANAR_U), dst->GetPitch(PLANAR_U), vf->GetReadPtr(PLANAR_U),
      vf->GetPitch(PLANAR_U), vf->GetRowSize(PLANAR_U), vf->GetHeight(PLANAR_U));
    if (alpha)
      BitBlt(dst->GetWritePtr(PLANAR_A), dst->GetPitch(PLANAR_A), vf->GetReadPtr(PLANAR_A),
        vf->GetPitch(PLANAR_A), vf->GetRowSize(PLANAR_A), vf->GetHeight(PLANAR_A));
  }

  copyFrameProps(vf, dst);

  *pvf = dst;
  return true;
}


void ScriptEnvironment::AtExit(IScriptEnvironment::ShutdownFunc function, void* user_data) {
  at_exit.Add(function, user_data);
}

// Registers a new VideoFrame (which shares an existing VFB via Subframe) into
// FrameRegistry2, with eager pruning of dead entries.
//
// Why subframe registration is needed:
// Even though the new subframe shares the source VFB, it must be registered so
// that GetFrameFromRegistry cannot wrongly reassign the VFB while any subframe
// still references it. The VFB refcount guards against reuse, but the registry
// is the mechanism by which VideoFrame objects are tracked and eventually recycled.
//
// Why pruning is needed:
// The naive approach (bare push_back) causes a memory leak when the source VFB
// belongs to a static-frame clip such as ColorBars() or BlankClip(). Those clips
// serve the same VFB for every GetFrame() call; its refcount never reaches 0.
// GetFrameFromRegistry only cleans up dead VideoFrame objects when it finds
// vfb->refcount == 0, so it never visits the static VFB's bucket. Each call to
// Subframe/SubframePlanar/MakePropertyWritable pushes a new entry; the subframe
// is used briefly, released (refcount drops to 0), but the dead VideoFrame object
// is never deleted. Over a long sequence (e.g. 107000 frames) this accumulates
// ~10 MB of dead VideoFrame objects.
//
// The fix:
// Before pushing, scan the bucket and delete all entries with refcount == 0,
// mirroring what GetFrameFromRegistry does during normal VFB recycling, but
// eagerly, for buckets it will never visit.
// For static-clip VFBs the vector stabilizes at exactly 2 entries:
//   [0] the original live frame  (refcount >= 2, untouched)
//   [1] the single current subframe (refcount == 0 by next call, pruned then)
// For normal (non-static) clips the VFB is recycled normally by
// GetFrameFromRegistry; the prune loop finds nothing and is a no-op.
//
// NOTE 1: AllocateFrame is intentionally excluded. It always creates a brand-new
// VFB with a fresh, empty bucket, so there are never stale entries to prune there.
//
// NOTE 2: Caller must hold memory_mutex before calling this function.
// All four call sites (AllocateFrame excluded) acquire memory_mutex
// via std::unique_lock<std::recursive_mutex> env_lock(memory_mutex)
// before reaching this point.
void ScriptEnvironment::RegisterSubFrameInRegistry(size_t vfb_size, VideoFrameBuffer* vfb, VideoFrame* new_frame)
{
  // caller must already hold memory_mutex
  auto& vec = FrameRegistry2[vfb_size][vfb];
  for (auto it = vec.begin(); it != vec.end(); ) {
    VideoFrame* f = it->frame;
    if (f->refcount == 0) {
      delete f; // ~VideoFrame()/DESTRUCTOR() deletes f->properties
      it = vec.erase(it);
    }
    else {
      ++it;
    }
  }
  vec.push_back(DebugTimestampedFrame(new_frame));
#ifdef _DEBUG
  // ListFrameRegistry(vfb_size, vfb_size, true);
#endif

}

PVideoFrame ScriptEnvironment::Subframe(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height) {

  if (src->GetFrameBuffer()->device->device_type == DEV_TYPE_CPU)
    if ((new_pitch | rel_offset) & (frame_align - 1))
      ThrowError("Filter Error: Filter attempted to break alignment of VideoFrame.");

  VideoFrame* subframe = src->Subframe(rel_offset, new_pitch, new_row_size, new_height);

  const AVSMap &avsmap = src->getConstProperties();
  if (propNumKeys(&avsmap) > 0)
    subframe->setProperties(avsmap);

  size_t vfb_size = src->GetFrameBuffer()->GetDataSize();

  // vector and maps needs locking
  std::unique_lock<std::recursive_mutex> env_lock(memory_mutex);
  assert(NULL != subframe);

  RegisterSubFrameInRegistry(vfb_size, src->GetFrameBuffer(), subframe);

  return subframe;
}

PVideoFrame ScriptEnvironment::SubframePlanar(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size,
  int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV) {
  if(src->GetFrameBuffer()->device->device_type == DEV_TYPE_CPU)
    if ((rel_offset | new_pitch | rel_offsetU | rel_offsetV | new_pitchUV) & (frame_align - 1))
      ThrowError("Filter Error: Filter attempted to break alignment of VideoFrame.");

  VideoFrame *subframe = src->Subframe(rel_offset, new_pitch, new_row_size, new_height, rel_offsetU, rel_offsetV, new_pitchUV);

  const AVSMap& avsmap = src->getConstProperties();
  if (propNumKeys(&avsmap) > 0)
    subframe->setProperties(avsmap);

  size_t vfb_size = src->GetFrameBuffer()->GetDataSize();

  // vector and maps needs locking
  std::unique_lock<std::recursive_mutex> env_lock(memory_mutex); // vector needs locking!
  assert(subframe != NULL);

  RegisterSubFrameInRegistry(vfb_size, src->GetFrameBuffer(), subframe);

  return subframe;
}

// alpha aware version
PVideoFrame ScriptEnvironment::SubframePlanar(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size,
  int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV, int rel_offsetA) {
  if (src->GetFrameBuffer()->device->device_type == DEV_TYPE_CPU)
    if ((rel_offset | new_pitch | rel_offsetU | rel_offsetV | new_pitchUV | rel_offsetA) & (frame_align - 1))
      ThrowError("Filter Error: Filter attempted to break alignment of VideoFrame.");
  VideoFrame* subframe;
  subframe = src->Subframe(rel_offset, new_pitch, new_row_size, new_height, rel_offsetU, rel_offsetV, new_pitchUV, rel_offsetA);

  const AVSMap& avsmap = src->getConstProperties();
  if (propNumKeys(&avsmap) > 0)
    subframe->setProperties(avsmap);

  size_t vfb_size = src->GetFrameBuffer()->GetDataSize();

  // vector and maps needs locking
  std::unique_lock<std::recursive_mutex> env_lock(memory_mutex);
  assert(subframe != NULL);

  RegisterSubFrameInRegistry(vfb_size, src->GetFrameBuffer(), subframe);

  return subframe;
}

void* ScriptEnvironment::ManageCache(int key, void* data) {
// An extensible interface for providing system or user access to the
// ScriptEnvironment class without extending the IScriptEnvironment
// definition.

  std::lock_guard<std::recursive_mutex> env_lock(memory_mutex);
  switch ((MANAGE_CACHE_KEYS)key)
  {
    // Called by Cache instances upon creation
  case MC_RegisterCache:
  {
    AvsCache* cache = reinterpret_cast<AvsCache*>(data);
    // The last registered cache is in the registry too: kept outside, it was never shrunk under
    // memory pressure, and in a GUI that is the display cache (largest frames, end of the chain).
    CacheRegistry.push_back(cache);
    FrontCache = cache;
    break;
  }
  // Called by Cache instances upon destruction
  case MC_UnRegisterCache:
  {
    AvsCache* cache = reinterpret_cast<AvsCache*>(data);
    if (FrontCache == cache)
      FrontCache = NULL;
    CacheRegistry.remove(cache);
    break;
  }
  // Called by Cache instances when they want to expand their limit
  case MC_NodAndExpandCache:
  {
    AvsCache* cache = reinterpret_cast<AvsCache*>(data);

    // Nod
    CacheRegistry.move_to_back(cache);

    // Given that we are within our memory limits,
    // try to expand the limit of those caches that
    // need it.
    // We try to expand most recently used caches first.

    int cache_cap = cache->SetCacheHints(CACHE_GET_CAPACITY, 0);
    int cache_reqcap = cache->SetCacheHints(CACHE_GET_REQUESTED_CAP, 0);
    if (cache_reqcap <= cache_cap)
      return 0;

    Device* device = cache->GetDevice();
    if (device->memory_used > device->memory_max * AvsCache::PressureMark())
    {
      // Over the limit: take away a cache slot from a cache instance that
      // hasn't been used since long (the same mark as GetNewFrame's).

      for (AvsCache* old_cache : CacheRegistry)
      {
        if (old_cache->GetDevice() != device) {
          continue;
        }
        int osize = old_cache->SetCacheHints(CACHE_GET_SIZE, 0);
        if (osize > old_cache->GetPressureFloor())
        {
          old_cache->SetCacheHints(CACHE_SET_MAX_CAPACITY, osize - 1);
          break;
        }
      } // for cit
    }
#ifdef _DEBUG
    _RPT2(0, "ScriptEnvironment::ManageCache increase capacity to %d cache_id=%s\n", cache_cap + 1, cache->FuncName.c_str());
#endif
    cache->SetCacheHints(CACHE_SET_MAX_CAPACITY, cache_cap + 1);

    break;
  }
  // Called by Cache instances when they are accessed
  case MC_NodCache:
  {
    AvsCache* cache = reinterpret_cast<AvsCache*>(data);
    CacheRegistry.move_to_back(cache);
    break;
  } // case
  case MC_RegisterMTGuard:
  {
    MTGuard* guard = reinterpret_cast<MTGuard*>(data);

    MTGuardRegistry.push_back(guard);

    break;
  }
  case MC_UnRegisterMTGuard:
  {
    MTGuard* guard = reinterpret_cast<MTGuard*>(data);
    for (auto& item : MTGuardRegistry)
    {
      if (item == guard)
      {
        item = NULL;
        break;
      }
    }
    break;
  }
  case MC_RegisterGraphNode:
  {
    FilterGraphNode* node = reinterpret_cast<FilterGraphNode*>(data);
    GraphNodeRegistry.push_back(node);
    break;
  }
  case MC_UnRegisterGraphNode:
  {
    FilterGraphNode* node = reinterpret_cast<FilterGraphNode*>(data);
    for (auto& item : GraphNodeRegistry)
    {
      if (item == node)
      {
        item = NULL;
        break;
      }
    }
    break;
  }
  case MC_QueryAvs25:
  case MC_QueryAvsPreV11C:
  {
    break; // not cache related
  }
  } // switch
  return 0;
}


bool ScriptEnvironment::PlanarChromaAlignment(IScriptEnvironment::PlanarChromaAlignmentMode key){
  bool oldPlanarChromaAlignmentState = PlanarChromaAlignmentState;

  switch (key)
  {
  case IScriptEnvironment::PlanarChromaAlignmentOff:
  {
    PlanarChromaAlignmentState = false;
    break;
  }
  case IScriptEnvironment::PlanarChromaAlignmentOn:
  {
    PlanarChromaAlignmentState = true;
    break;
  }
  default:
    break;
  }
  return oldPlanarChromaAlignmentState;
}

/* A helper for Invoke.
   Copy a nested array of 'src' into a flat array 'dst'.
   Returns the number of elements that have been written to 'dst'.
   If 'dst' is NULL, will still return the number of elements
   that would have been written to 'dst', but will not actually write to 'dst'.
*/
static size_t Flatten(const AVSValue& src, AVSValue* dst, size_t index, int level, const char* const* arg_names = NULL) {
  // level is starting from zero
  if (src.IsArray()
    && level == 0
    ) { // flatten for the first arg level
    const int array_size = src.ArraySize();
    for (int i=0; i<array_size; ++i) {
      if (!arg_names || arg_names[i] == 0)
        index = Flatten(src[i], dst, index, level+1);
    }
  } else {
    if (dst != NULL)
      dst[index] = src;
    ++index;
  }
  return index;
}

// Flatten (top level) for an owned argument array: the unnamed arguments are moved, not copied.
static void FlattenMove(AVSValue& src, AVSValue* dst, const char* const* arg_names) {
  if (src.IsArray()) {
    AVSValue* elements = src.ArrayDataMutable();
    size_t index = 0;
    for (int i = 0; i < src.ArraySize(); ++i)
      if (!arg_names || arg_names[i] == 0)
        dst[index++] = std::move(elements[i]);
  }
  else
    dst[0] = std::move(src);
}

// FlattenMove undone: the values go back to src, moved (or copied: then dst keeps them as well)
static void FlattenGiveBack(AVSValue& src, AVSValue* dst, const char* const* arg_names, bool copy) {
  if (src.IsArray()) {
    AVSValue* elements = src.ArrayDataMutable();
    size_t index = 0;
    for (int i = 0; i < src.ArraySize(); ++i)
      if (!arg_names || arg_names[i] == 0) {
        if (copy) elements[i] = dst[index++];
        else elements[i] = std::move(dst[index++]);
      }
  }
  else if (copy)
    src = dst[0];
  else
    src = std::move(dst[0]);
}

const Function* ScriptEnvironment::Lookup(const char* search_name, const AVSValue* args, size_t num_args,
  bool& pstrict, size_t args_names_count, const char* const* arg_names, IScriptEnvironment2* ctx)
{
  AVSValue avsv;
  if (ctx->GetVarTry(search_name, &avsv) && avsv.IsFunction()) {
    //auto& funcv = avsv.AsFunction(); // c++ strict conformance: cannot Convert PFunction to PFunction&
    const PFunction& funcv = avsv.AsFunction();
    const char* name = funcv->GetLegacyName();
    const Function* func = funcv->GetDefinition();
    if (name != nullptr) {
      // wrapped function
      search_name = name;
    }
    else if (AVSFunction::TypeMatch(func->param_types, args, num_args, false, threadEnv.get()) &&
      AVSFunction::ArgNameMatch(func->param_types, args_names_count, arg_names))
    {
      pstrict = AVSFunction::TypeMatch(func->param_types, args, num_args, true, threadEnv.get());
      return func;
    }
  }

  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);

  const Function *result = NULL;

  auto orig_args_names_count = args_names_count;

  size_t oanc;
  do {
    // if args_names_count>0 then a 2x2 loop, strict yes/no, with or without args name matching
    // if =0, 2x loop strict yes/no,without args name matching
    for (int strict = 1; strict >= 0; --strict) {
      pstrict = strict & 1;
      // first, look in loaded plugins or user defined functions
      result = plugin_manager->Lookup(search_name, args, num_args, pstrict, args_names_count, arg_names);
      if (result)
        return result;

      // then, look for a built-in function
      for (int i = 0; i < sizeof(builtin_functions)/sizeof(builtin_functions[0]); ++i)
        for (const AVSFunction* j = builtin_functions[i]; !j->empty(); ++j)
        {
          if (streqi(j->name, search_name)) {
            if (AVSFunction::TypeMatch(j->param_types, args, num_args, pstrict, ctx) &&
              AVSFunction::ArgNameMatch(j->param_types, args_names_count, arg_names))
              return j;
          }
        }
    }
    // Try again without arg name matching
    oanc = args_names_count;
    args_names_count = 0;
  } while (oanc);

  // If we got here it means the function has not been found.
  // If we haven't done so yet, load the plugins in the autoload folders
  // and try again.
  if (!plugin_manager->HasAutoloadExecuted())
  {
    plugin_manager->AutoloadPlugins();
    args_names_count = orig_args_names_count;
    return Lookup(search_name, args, num_args, pstrict, args_names_count, arg_names, ctx);
  }

  return NULL;
}

bool ScriptEnvironment::CheckArguments(const Function* func, const AVSValue* args, size_t num_args,
  bool &pstrict, size_t args_names_count, const char* const* arg_names)
{
  if (AVSFunction::TypeMatch(func->param_types, args, num_args, false, threadEnv.get()) &&
    AVSFunction::ArgNameMatch(func->param_types, args_names_count, arg_names))
  {
    pstrict = AVSFunction::TypeMatch(func->param_types, args, num_args, true, threadEnv.get());
    return true;
  }
  return false;
}

#ifdef LISTARGUMENTS
// debug
static void ListArguments(const char *name, const AVSValue& args, int &level, bool flattened) {
  if (!strcmp(name, "Import"))
    return;
  if (!strcmp(name, "Eval"))
    return;
  if (level == 0)
    fprintf(stdout, "------- %s (%s)\r\n", name, flattened ? "flattened" : "orig");
  level++;
  if (args.IsArray()) {
    const int as = args.ArraySize();
    fprintf(stdout, "Array, size=%d {\r\n", as);
    for (int i = 0; i < as; i++) {
      fprintf(stdout, "Element#%d\r\n", i);
      ListArguments(name, args[i], level, flattened);
    }
    fprintf(stdout, "}\r\n");
  }
  else {
    if (!args.Defined())
      fprintf(stdout, "Undefined\r\n");
    else if (args.IsBool())
      fprintf(stdout, "Bool %s\r\n", args.AsBool() ? "true" : "false");
    else if (args.GetType() == AvsValueType::VALUE_TYPE_LONG) // before IsInt() !
      fprintf(stdout, "Long %" PRId64 "\r\n", args.AsLong());
    else if (args.IsInt())
      fprintf(stdout, "Int %d\r\n", args.AsInt());
    else if (args.IsString())
      fprintf(stdout, "String %s\r\n", args.AsString());
    else if (args.GetType() == AvsValueType::VALUE_TYPE_FLOAT) // before IsFloat() !
      fprintf(stdout, "Float %f\r\n", args.AsFloatf());
    else if (args.IsFloat())
      fprintf(stdout, "Float/Double %lf\r\n", args.AsFloat());
    else if (args.IsFunction())
      fprintf(stdout, "Function\r\n");
    else if (args.IsClip())
      fprintf(stdout, "Clip\r\n");
    else
      fprintf(stdout, "Unknown type\r\n");
  }
  level--;
}

static void ListArguments2(const char* name, const AVSValue* args, int& level, bool flattened, int len) {
  if (!strcmp(name, "Import"))
    return;
  if (!strcmp(name, "Eval"))
    return;
  fprintf(stdout, "------- %s (%s)\r\n", name, flattened ? "flattened" : "orig");
  level++;
  for (int i = 0; i < len; i++) {
    ListArguments(name, *(args +i), level, flattened);
  }
}
#endif

// Index of the optional "[utf8]b" parameter in a signature (name case-insensitive, a single bool),
// counted the same way as the named argument step of Invoke_; -1 if there is none.
static int FindUtf8BoolParam(const char* param_types)
{
  int index = 0;
  for (const char* p = param_types; *p; ++p) {
    if (*p == '*' || *p == '+')
      continue;
    if (*p == '[') {
      const char* q = strchr(p + 1, ']');
      if (!q) break;
      if (q - (p + 1) == 4 && !_strnicmp(p + 1, "utf8", 4) && q[1] == 'b' && q[2] != '*' && q[2] != '+')
        return index;
      p = q + 1; // the type character
      if (!*p) break;
    }
    index++;
  }
  return -1;
}

bool ScriptEnvironment::Invoke_(AVSValue *result, const AVSValue& implicit_last,
  const char* name, const Function *f, const AVSValue& args, const char* const* arg_names,
  InternalEnvironment* env_thread, bool is_runtime, int script_utf8, bool* args_moved)
{
  if (args_moved)
    *args_moved = false;

  const int args_names_count = (arg_names && args.IsArray()) ? args.ArraySize() : 0;

  if (name == nullptr) {
    // for debug printing
    name = "<anonymous function>";
  }

  // Step #1: Flattening
  // arrays received in the place of unnamed parameters are flattened back
  // to have them as a list again, in order to be compatible with Avisynth's "array elements as comma
  // delimited parameters" definition style.

  // get how many args we will need to store
  size_t args2_count = Flatten(args, NULL, 0, 0, arg_names);
  if (args2_count > ScriptParser::max_args)
    ThrowError("Too many arguments passed to function (max. is %d)", ScriptParser::max_args);

  // flatten unnamed args
  std::vector<AVSValue> args2(args2_count + 1, AVSValue());
  args2[0] = implicit_last;
  // args_moved: the caller's own array (see InternalEnvironment::Invoke_), moved; given back below if needed
  AVSValue* owned_args = args_moved ? const_cast<AVSValue*>(&args) : nullptr;
  if (owned_args)
    FlattenMove(*owned_args, args2.data() + 1, arg_names);
  else
    Flatten(args, args2.data() + 1, 0, 0, arg_names);
  auto give_back = [&](bool copy) {
    if (owned_args)
      FlattenGiveBack(*owned_args, args2.data() + 1, arg_names, copy);
  };

#ifdef LISTARGUMENTS
  // debug list of Invoke arguments before-after flattening
  int level = 0;
  ListArguments(name, args, level, false); // unflattened remark
  ListArguments2(name, args2.data()+1, level, true, args2_count); // flattened remark
#endif

  // Step #2: Arguments check and function detection by matching signature.

  bool strict = false;
  int argbase = 1;
  if (f != nullptr) {
    // check arguments
    if (!this->CheckArguments(f, args2.data() + 1, args2_count, strict, args_names_count, arg_names)) {
      if (!implicit_last.Defined() ||
        !this->CheckArguments(f, args2.data(), args2_count + 1, strict, args_names_count, arg_names)) {
        give_back(false);
        return false;
      }
      argbase = 0;
      args2_count += 1;
    }
  }
  else {
    // Because only one level is flattened, for 2+ Dimension arrays result are
    // at least two parameters which are still arrays)
    // [3,4,5] is flattened as 3,4,5
    // clip, [[2,3], [3,4,5]] is flattened as clip, [2,3], [3,4,5]

    // find matching function
    f = this->Lookup(name, args2.data() + 1, args2_count, strict, args_names_count, arg_names, env_thread);
    if (!f)
    {
      if (!implicit_last.Defined()) {
        give_back(false);
        return false;
      }
      // search function definitions with implicite "last" given
      f = this->Lookup(name, args2.data(), args2_count + 1, strict, args_names_count, arg_names, env_thread);
      if (!f) {
        give_back(false);
        return false;
      }
      argbase = 0;
      args2_count += 1;
    }
  }

  // Problem: Animate has parameter signature both "iis.*" and "ciis.*"
  //   ColorBars()
  //   Animate(0, 100, "blur", 0.1, 1.5)
  // Here we find "iis.*" but it turns out that its given function parameter "Blur" requires a clip
  // Thus we got an exception later during the filter instantiation (really it is "Blur" who throws the exception)
  // (see comment Issue20200818 later).
  // Expression evaluator would catch NotFound and reissue _Invoke with a forced implicit_last in args.

  // Owned arguments: the caller retries with "last" on a NotFound from the call (see CallEvaluated).
  // A script function never lets one out (every call in its body turns it into an error): its
  // arguments are used up. Otherwise, when a retry can come, they are copied back (as Flatten did).
  if (owned_args) {
    if (!AVSFunction::IsScriptFunction(f) && implicit_last.IsClip())
      give_back(true);
    else
      *args_moved = true;
  }

  // Step #3: Unnamed arguments

  // combine unnamed args into arrays
  size_t src_index = 0;
  const char* p = f->param_types;

  std::vector<AVSValue> args3;
  std::vector<bool> args3_really_filled;

  // From here on args2 is read only for its clips (MT chain detection below), the other values are
  // moved into args3, not copied. Clips are copied (a reference count).
  auto take = [](AVSValue& v) -> AVSValue { return v.IsClip() ? AVSValue(v) : AVSValue(std::move(v)); };

  bool last_was_named = false;
  while (*p) {
    if (*p == '[') {
      // named parameter check: between brackets (no name validity check, empty is valid as well)
      const char* pstart = p + 1;
      p = strchr(pstart, ']');
      if (!p) break;
      last_was_named = true;
      p++; // skip closing bracket
    }
    else if (((p[1] == '*') || (p[1] == '+'))) {
      // Case of unnamed arrays or named arrays
      // Special named array: [] with no real name
      // Pre 3.6: filling up named arrays with names from script level was not possible.
      // Memo: array function signature types: * means "zero or more". + means "one or more"
      // Example fake-named array: the first clip array parameter of BlankClip "[]c*[length]i etc.
      // Some functions with array signatures:
      //   Select i.+
      //   SelectEvery: cii*
      //   Format: s.*
      //   MPP_SharedMemoryServer: csi[aux_clips]c*[max_cache_frames]i
      //   BlankClip []c*[length]i (fake named array)
      //   ArrayGet .i+
      //   ArraySize .
      //   Array/ArrayCreate .*: [[2,3,4], [1,2]] -> [2,3,4], [1,2]
      //   user_script_function(clip, int_array) c[]i*
      // Pre v3.6 script-level array definition: autodetect comma separated list elements
      // The parser detects the end of array: the next argument type is different.
      // Since the end of free-typed (".+" or ".*") arrays cannot be recognized, they are allowed to appear
      // only at the very end of the parameter signature
      // Option since 3.6: bracket-style array definition syntax
      size_t start = src_index;
      const char arg_type = *p;


      if (src_index < args2_count &&
        args2[argbase + src_index].IsArray() 
        // After flattening this only happens when an explicite array was passed.
        // typed array recognition is easy and unambigous
        && arg_type != '.' // to avoid .+ case when one can pass array of arrays like [[1,2,3],[4,5]] flattened to [1,2,3],[4,5]
        )
      {
        if (arg_type != '.') {
          if (!AVSFunction::SingleTypeMatchArray(arg_type, args2[argbase + src_index], strict))
            ThrowError("Array elements do not match with the specified type in function %s", name);
        }

        if(p[1] == '+' && args2[argbase + src_index].ArraySize() == 0) // one or more
          ThrowError("An array with zero element size was given to function %s which expects a 'one-or-more' style array argument", name);
        args3.push_back(take(args2[argbase + src_index]));
        args3_really_filled.push_back(true); // valid array content
        src_index++;
      }
      else
      {
        // Collect consecutive similary-typed parameters into an array by automatic detection of its end:
        // The end of a simple-typed array:
        // - when the comma separated parameter list is changing type
        // - no more parameters (list ends)
        // E.g. collect values into an integer array (i*) until values in the list are still integers.
        // The array collection in parameter sequence 1, 2, 3, "hello1", "hello2" will stop before "hello1"
        // because type is changed from i to s.
        // This is why the end of an 'any-type' array (.*) cannot be detected from a comma delimited list:
        // no stopping condition (no type), only the end of list can stop collecting.
        while ((src_index < args2_count)) {
          const bool match = AVSFunction::SingleTypeMatch(arg_type, args2[argbase + src_index], strict);
          if (!match)
            break;
          src_index++;
        }
        size_t size = src_index - start; // so we have size number of items detected. Put them back into an array.
        assert(args2_count >= size);

        // Even if the AVSValue below is an array of zero size, we can't skip adding it to args3,
        // because filters like BlankClip []c* or MPP_SharedMemoryServer might still be expecting it.
        // 3.7.1.: This statement is no longer true. BlankClip was modified to handle Undefined AVSValue instead of array[] properly

/*
  Considerations on resolving parameter handling for "array of anything" parameter when array(s) would be passed directly.
  Memo:
  - Avisynth signature: .* or .+
  - Script function specifier val_array or val_array_nz

  When parameter signature is array of anything (.* or .+) and the
  parameter is passed unnamed (even if it is a named parameter) then
  there is an ambiguos situation which 

  Giving a parameter list of 1,2,3 will be detected as [1,2,3] (compatibility: list is grouped together into an array internally).
  E.g. 1 will be detected as [1]
  Passing nothing from an Avisynth script in the place of the parameter will be detected as [] (array size is zero, value is defined)
  initially, then later in the named parameter processing procedure it can be overridden directly by a named value.
  
  This rule means that a directly given script array e.g. [1,2,3] will be detected as [[1,2,3]], because unnamed and untyped parameters are
  put together into an array, which has the size of the list. This is a list of 1 element which happens to be an array.
  Avisynth cannot 'guess' whether we want to define a single array directly or this array is the only one part of the list.
  So an unnamedly passed [1,2,3] will appear as [ [1,2,3] ] in the unnamed "array of anything" parameter value.

  Syntax hint:
  When someone would like to pass a directly specified array (e.g. [1,2,3] instead of 1,2,3) to a .+ or .* parameter
  the parameter must be passed by name to avoid ambiguity!

  Example script function definition:
    function foo(val_array "n")

  Value seen inside the function body:
      Call                          Value of n
      foo()                         Undefined
      foo(1)                        [1] (*)
      foo(1,2,3)                    [1,2,3] (*)
      foo([1,2,3])            !     [[1,2,3]] (*)
      foo([1,2,3],[4,5])      !     [[1,2,3],[4,5]] (*)
      foo(n=[1,2,3])                [1,2,3]
      foo(n=[[1,2,3],[4,5]])        [[1,2,3],[4,5]]
      foo(n=[])                     []
      foo(n=1)                      [1] (**)
      foo(n="hello")                ["hello"]  (**)

    *  compatible Avisynth way: comma delimited consecutive values form an array
    ** simple-type value passed to a named array parameter will be created as a 1-element real array

      // unnamed signature
    function foo(val_array n)
      Call                          n
      foo()                         [] (defined and array size is zero) Avisynth compatible behaviour
*/

        if (size == 0 && p[1] == '+') // '+': one or more
        {
          if(!last_was_named)
            ThrowError("A zero-sized array (or empty parameter list) appeared in the place of an unnamed parameter to function %s which expects a 'one-or-more' style array argument", name);
          args3.push_back(AVSValue()); // push undefined
          args3_really_filled.push_back(false); // zero sized (not found) array can be specified later with argname
        }
        else {
          if (size == 0) {
            if (last_was_named)
              args3.push_back(AVSValue());
            // Named array is left Undefined here. In a later section it can be overridden with named argument
            // This ensures that passing empty [] is different than not passing anything (Defined() vs. Undefined())
            // because of this (undefined instead of zero-sized array) BlankClip was changed to handle to allow the parameter as undefined.
            else {
              args3.push_back(AVSValue(NULL, 0));
              // Unnamed parameter: array of zero size.
              // Fixme cosmetics: Maybe this one even cannot be reached, because an unnamed compulsory parameter cannot be 'zero or more' array
            }
          }
          else {
            // create a proper array from the list of elements (moved; clips copied back to args2, see take)
            AVSValue* list = args2.data() + argbase + start;
            args3.push_back(AVSValue::ArrayFromMoved(list, (int)size));
            for (size_t i = 0; i < size; i++)
              if (args3.back()[(int)i].IsClip())
                list[i] = args3.back()[(int)i];
          }

          if (last_was_named && size > 0)
            args3_really_filled.push_back(true); // valid array content
          else
            args3_really_filled.push_back(false); // zero sized (not found) array can be specified later with argname
        }
      }

      p += 2; // skip type-char and '*' or '+'
      last_was_named = false;
    }
    else {
      if (src_index < args2_count) {
        // At this point we could still have an array in AVSValue because a directly given (e.g. [1,2,3]) array is accepted at the place of a "." (any) type
        // The signature checker recognizes and reports a signature match in AVSFunction::TypeMatch
        // Example call: fn([1,2,3]) where fn has a signature of "c[n]."
        // Allowing it does not do any harm
        // FIXME, When removed, we'd better remove the limitation in (look for: QWERTZUIOP)
#ifdef DISABLE_ARRAYS_WHEN_DOT_ALONE
        if (args2[argbase + src_index].IsArray() && p[0] != 'a') {
          ThrowError((std::string("An array is passed to a non-array parameter type in function ") + std::string(name)).c_str());
        }
        else 
#endif
        {
          args3.push_back(take(args2[argbase + src_index]));
        }
        args3_really_filled.push_back(true);
      }
      else {
        args3.push_back(AVSValue());
        args3_really_filled.push_back(false);
      }
      src_index++;
      p++;
      // Skip possible array marker for named arrays like [colors]f+
      // Note: this declaration style is recognized only for versions >= 3.5.3
      // so plugins using this syntax won't load/work with older AviSynth versions
      // Older versions without this check will report various errors like "named parameter was given more than once"
      // but only when given with names. Providing a named parameter as unnamed was possible from 
      // direct plugin use formerly as well.
      if ((p[0] == '*') || (p[0] == '+'))
        p++;

      last_was_named = false;
    }
  }
  if (src_index < args2_count)
    ThrowError("Too many arguments to function %s", name);

  // Step #4: Named arguments

  // copy named args
  for (int i = 0; i<args_names_count; ++i) {
    if (arg_names[i]) {
      size_t named_arg_index = 0;
      for (const char* p = f->param_types; *p; ++p) {
        if (*p == '*' || *p == '+') {
          continue;   // without incrementing named_arg_index
        }
        else if (*p == '[') {
          p += 1;
          const char* q = strchr(p, ']');
          if (!q) break;
          if (strlen(arg_names[i]) == size_t(q - p) && !_strnicmp(arg_names[i], p, q - p)) {
            // we have a match
            if (args3[named_arg_index].Defined() && args3_really_filled[named_arg_index]) {
              // when a parameter like named array was filled as an empty array
              // from the unnamed section we don't throw error for the first time
              ThrowError("Script error: the named argument \"%s\" was passed more than once (twice as named or first unnamed then named) to %s", arg_names[i], name);
            }
            else if (args[i].Defined() && args[i].IsArray() && ((q[2] == '*' || q[2] == '+')) && !AVSFunction::SingleTypeMatchArray(q[1], args[i], false))
            {
              // e.g. passing colors=[235, 128, "Hello"] to [colors]f+
              ThrowError("Script error: the named array argument \"%s\" to %s had a wrong element type", arg_names[i], name);
            }
            else if (args[i].Defined() && !args[i].IsArray() && !AVSFunction::SingleTypeMatch(q[1], args[i], false))
            {
              ThrowError("Script error: the named argument \"%s\" to %s had the wrong type (passed '%c')", arg_names[i], name, args[i].GetType(), q[1]);
            }
            else {
              if (args[i].Defined() && args[i].IsArray()) {
                // e.g. foo(sigma=[1.0, 1.1]) to [sigma]f is invalid 
                if (!(q[2] == '*' || q[2] == '+') && q[1] != '.' && q[1] != 'a')
                  ThrowError("Script error: the named argument \"%s\" to %s had the wrong type (passed an array to a non-array and not-any parameter)", arg_names[i], name);
                if (q[2] == '+' && args[i].ArraySize() == 0)
                  ThrowError("Script error: the named argument \"%s\" to %s is a 'one-or-more' element style array but had zero element count.", arg_names[i], name);
              }
              // Note (after having array type parameters in script functions)
              // When passing a simple value to an array parameter, we should really make an array of it
              // or else script function parameters of array types won't see this parameter as an array inside the function body.
              // Note: Unlike AVS scripts a real plugin - through Avisynth interface - is 
              // - allowed to index an AVSValue which is not even an array. Index 0 returns the simple-type value itself.
              // - calling AVSValue ArraySize() returns 1
              // But an AVS script syntax indexing and ArraySize() requires a real array, simple base type is not allowed there.
              if(args[i].Defined() && !args[i].IsArray() && (q[2] == '*' || q[2] == '+' || q[1] == 'a'))
                args3[named_arg_index] = AVSValue(&args[i],1); // really create an array with one element
              else
                args3[named_arg_index] = args[i];
              args3_really_filled[named_arg_index] = true;
              goto success;
            }
          }
          else {
            p = q + 1;
          }
        }
        named_arg_index++;
      }
      // failure
      ThrowError("Script error: %s does not have a named argument \"%s\"", name, arg_names[i]);
    success:;
    }
  }


  // Step #5: a call written in a UTF-8 script (one that starts with a BOM): an optional [utf8]b
  // parameter that the script did not pass gets true. Core and plugin functions read their
  // strings (file names, text) as UTF-8 then. An explicit utf8=false still wins.
  // Public Invoke calls (plugins) made during such a call get it as well: a wrapper (e.g. GRunT's
  // WriteFile, which shadows the core one) passes the script's strings on. Hosts calling from outside
  // a script (flag false) get no injection.
  // Parsers made during the call (Eval, ScriptClip...) inherit the flag; public Invoke calls keep the
  // current one (top level: false).
  const bool call_utf8 = script_utf8 == InternalEnvironment::SCRIPT_UTF8_KEEP ? env_thread->GetScriptUtf8() : script_utf8 != 0;
  if (call_utf8) {
    const int utf8_index = FindUtf8BoolParam(f->param_types);
    if (utf8_index >= 0 && utf8_index < (int)args3.size()
      && !args3_really_filled[utf8_index] && !args3[utf8_index].Defined())
      args3[utf8_index] = true;
  }
  ScriptUtf8Scope script_utf8_scope(call_utf8);

  // end of parameter matching and parsing

  if(is_runtime) {
    // Invoked by a thread or GetFrame. args3 is not used after this: moved, not copied
    AVSValue funcArgs = AVSValue::ArrayFromMoved(args3.data(), (int)args3.size());

    // 2.5 and pre-V11 C plugins get long and double converted, like in FilterConstructor
    if (f->isPluginAvs25 || f->isPluginPreV11C)
      ArgsTo32bit(funcArgs, f->isPluginPreV11C);

    if (f->isPluginAvs25) // like GRunT's AverageLuma wrapper
      *result = f->apply(funcArgs, f->user_data, (IScriptEnvironment*)((IScriptEnvironment_Avs25*)env_thread));
    else if (f->isPluginPreV11C)
      *result = f->apply(funcArgs, f->user_data, (IScriptEnvironment*)((IScriptEnvironment_AvsPreV11C*)env_thread));
    else {
      // built-in functions: 16 bit float clips through 32 bit float when the function has no 16 bit float code
      *result = ApplyWithFloat16Wrap(f, std::move(funcArgs), env_thread,
        [](const Function* fn, AVSValue&& a, void* ctx) -> AVSValue {
          return fn->apply(std::move(a), fn->user_data, static_cast<InternalEnvironment*>(ctx));
        }, env_thread);
    }
    return true;
  }

  // 3.7.2: changed memory_mutex to invoke_mutex
  // Concurrent GetFrame with Invoke causes deadlock.
  // Healing mode #2
  std::lock_guard<std::recursive_mutex> env_lock(invoke_mutex);

  // Concurrent GetFrame with Invoke causes deadlock.
  // Increment this variable when Invoke running
  // to prevent submitting job to threadpool
  // Healing mode #1 from Neo
  ThreadCallState::ScopedInvokeLevel invoke_level;

  // chainedCtor is true if we are being constructed inside/by the
  // constructor of another filter. In that case we want MT protections
  // applied not here, but by the Invoke() call of that filter.
  const bool chainedCtor = invoke_stack.size() > 0;

  MtModeEvaluator mthelper;

  // Save clips whether one of them is returned unaltered after Invoke
  std::vector<IClip*> clip_parameters_raw;

  bool foundClipArgument = false;
  for (int i = argbase; i < (int)args2.size(); ++i)
  {
    auto& argx = args2[i];
    // todo PF 161112 new arrays: recursive look into arrays whether they contain clips
    if (argx.IsClip())
    {
      foundClipArgument = true;

      const PClip &clip = argx.AsClip();
      IClip *clip_raw = (IClip*)((void*)clip);
      ClipDataStore *data = this->ClipData(clip_raw);
      // Save clips whether one of them is returned unaltered after Invoke
      clip_parameters_raw.push_back(clip_raw);

      if (!data->CreatedByInvoke)
      {
#ifdef _DEBUG
        _RPT3(0, "ScriptEnvironment::Invoke.AddChainedFilter %s thread %d this->DefaultMtMode=%d\n", name, GetCurrentThreadId(), (int)this->DefaultMtMode);
#endif
        mthelper.AddChainedFilter(clip, this->DefaultMtMode);
      }
    }
  }
  bool isSourceFilter = !foundClipArgument;

  // Capture call-time parameter values for filter-prop injection.
  // Must run before funcCtor (which moves args3) so we can read args3 here.
  // Using args3 (by now it is fully resolved) lets us match both positional and named call args.
  // For 99.9% of filters (not in FilterPropMap) this is just one fast O(1) map lookup.
  // Memo: f->param_types is the full function parameter signature.
  const std::vector<PropEntry>* prop_entries_to_inject = nullptr;
  std::vector<PropEntry> captured_entries;
  if (f->name != nullptr) {
    const std::string fname_for_prop = NormalizeString(f->canon_name ? f->canon_name : f->name);
    auto prop_it = FilterPropMap.find(fname_for_prop);
    if (prop_it == FilterPropMap.end() && f->canon_name != nullptr)
      prop_it = FilterPropMap.find(NormalizeString(f->name));
    if (prop_it != FilterPropMap.end()) {
      bool needs_capture = false;
      for (const auto& e : prop_it->second)
        if (!e.value.Defined() || !e.param_name.empty()) { needs_capture = true; break; }
      if (needs_capture) {
        // Scan f->param_types for a [name]type parameter, return its args3 index or -1.
        // Works for both positional and named call args because args3 is fully resolved.
        auto findParamIdx = [&](const char* pname) -> int {
          int idx = 0;
          for (const char* p = f->param_types; *p; ++p) {
            if (*p == '*' || *p == '+') continue; // modifier, doesn't add a new slot
            if (*p == '[') {
              ++p;
              const char* q = strchr(p, ']');
              if (!q) break;
              if (!_strnicmp(pname, p, q - p) && strlen(pname) == size_t(q - p))
                return idx; // found: args3[idx] holds this param's value
              p = q + 1;    // advance to type char, outer ++p moves past it
            }
            idx++;
          }
          return -1;
        };
        auto scalarMatch = [](const AVSValue& actual, const AVSValue& candidate) -> bool {
          if (actual.IsString() && candidate.IsString())
            return _stricmp(actual.AsString(), candidate.AsString()) == 0;
          // bool and int are interchangeable: true==1, false==0
          if ((actual.IsInt() || actual.IsBool()) && (candidate.IsInt() || candidate.IsBool())) {
            int64_t a = actual.IsInt()    ? actual.AsLong()             : (actual.AsBool()    ? 1LL : 0LL);
            int64_t c = candidate.IsInt() ? candidate.AsLong()          : (candidate.AsBool() ? 1LL : 0LL);
            return a == c;
          }
          return (actual.IsFloat() && candidate.IsFloat() &&
                  actual.AsFloat() == candidate.AsFloat());
        };
        captured_entries = prop_it->second; // copy to resolve
        for (auto& entry : captured_entries) {
          if (!entry.param_name.empty()) {
            // Conditional: find formal param 'param_name' in args3 and compare to param_match.
            // param_match may be a scalar or an alias array (any element satisfies).
            // Works for positional and named call sites alike.
            int idx = findParamIdx(entry.param_name.c_str());
            if (idx < 0 || idx >= (int)args3.size() || !args3[idx].Defined()) {
              entry.key.clear(); // param not in signature or not provided: skip
            } else {
              const AVSValue& actual = args3[idx];
              bool matched = false;
              if (entry.param_match.IsArray()) {
                for (int j = 0; j < entry.param_match.ArraySize() && !matched; ++j)
                  matched = scalarMatch(actual, entry.param_match[j]);
              } else {
                matched = scalarMatch(actual, entry.param_match);
              }
              if (!matched)
                entry.key.clear(); // condition not met: skip
            }
          } else if (!entry.value.Defined()) {
            // Unconditional capture: find formal param named entry.key in args3.
            int idx = findParamIdx(entry.key.c_str());
            if (idx >= 0 && idx < (int)args3.size() && args3[idx].Defined())
              entry.value = args3[idx];
            // Still undefined: param not found or not passed; skipped at injection
          }
        }
        prop_entries_to_inject = &captured_entries;
      } else {
        prop_entries_to_inject = &(prop_it->second); // all entries have static values
      }
    }
  }

  // Capture passthrough source clip before funcCtor moves args3.
  // Only set when the filter is registered in FilterPropPassthroughSet AND args3[0] is a clip.
  PClip prop_passthrough_src;
  if (f->name != nullptr) {
    const std::string fname_pt = NormalizeString(f->canon_name ? f->canon_name : f->name);
    bool in_set = FilterPropPassthroughSet.count(fname_pt) > 0;
    if (!in_set && f->canon_name != nullptr)
      in_set = FilterPropPassthroughSet.count(NormalizeString(f->name)) > 0;
    if (in_set && !args3.empty() && args3[0].IsClip())
      prop_passthrough_src = args3[0].AsClip();
  }

  auto call_env = f->isPluginAvs25 || f->isPluginPreV11C ? nullptr : threadEnv.get();
  auto call_env25 = f->isPluginAvs25 ? threadEnv.get()->GetEnv25() : nullptr;
  auto call_envPreV11C = f->isPluginPreV11C ? threadEnv.get()->GetEnvPreV11C() : nullptr;
  // ... and we're finally ready to make the call
  std::unique_ptr<const FilterConstructor> funcCtor =
    std::make_unique<const FilterConstructor>(call_env, call_env25, call_envPreV11C, f, &args2, &args3,
      call_utf8);
  _RPT1(0, "ScriptEnvironment::Invoke after funcCtor make unique %s\r\n", name);

  // args2 and args3 are not valid after this point anymore

  bool is_mtmode_forced;
  bool filterHasSpecialMT = this->GetFilterMTMode(f, &is_mtmode_forced) == MT_SPECIAL_MT;

  bool instantiated_clip_unaltered = false;
#ifdef _DEBUG
  bool cache_guard_called = false;
#endif

  if (filterHasSpecialMT) // pre-avs 3.6 workaround for MP_Pipeline
  {
    *result = funcCtor->InstantiateFilter();
#ifdef _DEBUG
    _RPT1(0, "ScriptEnvironment::Invoke done funcCtor->InstantiateFilter %s\r\n", name);
#endif
    if ((*result).IsClip()) {
      // PropPassthrough: forward input frame properties for old filters that drop them.
      // Inserted before SetFilterProp entries so specific injections override inherited props.
      if (prop_passthrough_src)
        *result = new PropPassthrough((*result).AsClip(), prop_passthrough_src, threadEnv.get());
      // property injection
      if (prop_entries_to_inject != nullptr) {
        for (const auto& entry : *prop_entries_to_inject) {
          if (entry.key.empty()) continue;
          if (!entry.value.Defined()) continue;
          const char* saved_key = threadEnv->SaveString(entry.key.c_str());
          AVSValue prop_args[4] = { *result, AVSValue(saved_key), entry.value, AVSValue(entry.mode) };
          *result = SetProperty::Create(AVSValue(prop_args, 4), (void*)0, threadEnv.get());
        }
      }
    }
  }
  else if (funcCtor->IsScriptFunction())
  {
    // Eval, EvalOop, Import and user defined script functions
    // Warn user if he set an MT-mode for a script function
    if (this->FilterHasMtMode(f))
    {
      OneTimeLogTicket ticket(LOGTICKET_W1010, f);
      LogMsgOnce(ticket, LOGLEVEL_WARNING, "An MT-mode is set for %s() but it is a script function. You can only set the MT-mode for binary filters, for scripted functions it will be ignored.", f->name);
    }

    *result = funcCtor->InstantiateFilter(true); // called once: the arguments are moved, not copied
#ifdef _DEBUG
    _RPT1(0, "ScriptEnvironment::Invoke done funcCtor->InstantiateFilter %s\r\n", name);
#endif
    if ((*result).IsClip()) {
      if (prop_passthrough_src)
        *result = new PropPassthrough((*result).AsClip(), prop_passthrough_src, threadEnv.get());
      if (prop_entries_to_inject != nullptr) {
        for (const auto& entry : *prop_entries_to_inject) {
          if (entry.key.empty()) continue;
          if (!entry.value.Defined()) continue;
          const char* saved_key = threadEnv->SaveString(entry.key.c_str());
          AVSValue prop_args[4] = { *result, AVSValue(saved_key), entry.value, AVSValue(entry.mode) };
          *result = SetProperty::Create(AVSValue(prop_args, 4), (void*)0, threadEnv.get());
        }
      }
    }
  }
  else
  {
#ifdef _DEBUG
    AvsCache *PrevFrontCache = FrontCache;
#endif

    AVSValue fret;

    invoke_stack.push(&mthelper);
    try
    {
      fret = funcCtor->InstantiateFilter();

      // Detect whether one of the parameter clip was returned unaltered.
      // Introduce bool instantiated_clip_unaltered.
      if (fret.IsClip()) {
        const PClip& clip = fret.AsClip();
        IClip* clip_raw = (IClip*)((void*)clip);
        for (auto comparewith : clip_parameters_raw) {
          if (comparewith == clip_raw) {
            _RPT1(0, "ScriptEnvironment::Invoke funcCtor->InstantiateFilter %s returned the very same clip unaltered that was in a parameter\r\n", name);
            instantiated_clip_unaltered = true;
            break;
          }
        }
      }

      invoke_stack.pop();
    }
    catch (...)
    {
      // comment: Issue20200818
      invoke_stack.pop();
      throw;
    }

    // Determine MT-mode, as if this instance had not called Invoke()
    // in its constructor. Note that this is not necessary the final
    // MT-mode.
    // PF 161012 hack(?) don't call if prefetch. If effective mt mode is MT_MULTI, then
    // Prefetch create gets called again
    // Prefetch is activated above in: fret = funcCtor->InstantiateFilter();
    if (fret.IsClip() && (f->name == nullptr || strcmp(f->name, "Prefetch")))
    {
      const PClip &clip = fret.AsClip();

      bool is_mtmode_forced;
      this->GetFilterMTMode(f, &is_mtmode_forced);
      MtMode mtmode = MtModeEvaluator::GetMtMode(clip, f, threadEnv.get());

      if (chainedCtor)
      {
        // Propagate information about our children's MT-safety
          // to our parent.
        invoke_stack.top()->Accumulate(mthelper);

        // Add our own MT-mode's information to the parent.
        invoke_stack.top()->Accumulate(mtmode);

        *result = std::move(fret);
      }
      else
      {
        if (!is_mtmode_forced) {
          mtmode = mthelper.GetFinalMode(mtmode);
        }

        // Special handling for source filters
        if (isSourceFilter
          && MtModeEvaluator::UsesDefaultMtMode(clip, f, threadEnv.get())
          && (MT_SERIALIZED != mtmode))
        {
          mtmode = MT_SERIALIZED;
          OneTimeLogTicket ticket(LOGTICKET_W1001, f);
          LogMsgOnce(ticket, LOGLEVEL_INFO, "%s() does not have any MT-mode specification. Because it is a source filter, it will use MT_SERIALIZED instead of the default MT mode.", f->canon_name);
        }

        // pass current directory as well, in order to remember it when a MT_MULTI_INSTANCE filter is populated to threads during Prefetch
        auto current_directory = CWDChanger::GetCurrentWorkingDirectory(); // wstring on Windows, string on POSIX

        // Do dot create MTGuard on an already existing clip
        if (!instantiated_clip_unaltered) {
          *result = MTGuard::Create(mtmode, clip, std::move(funcCtor), current_directory.c_str(), threadEnv.get());

          IClip *clip_raw = (IClip*)((void*)clip);
          ClipDataStore *data = this->ClipData(clip_raw);
          data->CreatedByInvoke = true;
        }
        else {
          *result = clip;
        }
      } // if (chainedCtor)

      // Nekopanda: moved here from above.
      // some filters invoke complex filters in its constructor, and they need cache.
      // pf: Do not introduce (another) cache on an existing PClip
      if (!instantiated_clip_unaltered) {
        AVSValue args_cacheguard[2]{ *result, f->name };
        *result = CacheGuard::Create(AVSValue(args_cacheguard, 2), NULL, threadEnv.get());
#ifdef _DEBUG
        cache_guard_called = true;
#endif

        // Check that the filter returns zero for unknown queries in SetCacheHints().
        // This is actually something we rely upon.
        if ((clip->GetVersion() >= 5) && (0 != clip->SetCacheHints(CACHE_USER_CONSTANTS, 0)))
        {
          OneTimeLogTicket ticket(LOGTICKET_W1002, f);
          LogMsgOnce(ticket, LOGLEVEL_WARNING, "%s() violates semantic contracts and may cause undefined behavior. Please inform the author of the plugin.", f->canon_name);
        }

        // Warn user if the MT-mode of this filter is unknown
        if (MtModeEvaluator::UsesDefaultMtMode(clip, f, threadEnv.get()) && !isSourceFilter)
        {
          OneTimeLogTicket ticket(LOGTICKET_W1004, f);
          LogMsgOnce(ticket, LOGLEVEL_WARNING, "%s() has no MT-mode set and will use the default MT-mode. This might be dangerous.", f->canon_name);
        }

        // Warn user if he forced an MT-mode that differs from the one specified by the filter itself
        if (is_mtmode_forced
          && MtModeEvaluator::ClipSpecifiesMtMode(clip)
          && MtModeEvaluator::GetInstanceMode(clip) != mtmode)
        {
          OneTimeLogTicket ticket(LOGTICKET_W1005, f);
          LogMsgOnce(ticket, LOGLEVEL_WARNING, "%s() specifies an MT-mode for itself, but a script forced a different one. Either the plugin or the script is erronous.", f->canon_name);
        }

        // Inform user if a script unnecessarily specifies an MT-mode for this filter
        if (!is_mtmode_forced
          && this->FilterHasMtMode(f)
          && MtModeEvaluator::ClipSpecifiesMtMode(clip))
        {
          OneTimeLogTicket ticket(LOGTICKET_W1006, f);
          LogMsgOnce(ticket, LOGLEVEL_INFO, "Ignoring unnecessary MT-mode specification for %s() by script.", f->canon_name);
        }
      }

      // Auto-inject registered frame properties for this filter, outside !instantiated_clip_unaltered:
      // rules apply even when the filter returned a parameter clip unaltered.
      // PropPassthrough wraps first so specific SetFilterProp entries override inherited props.
      if ((*result).IsClip()) {
        if (prop_passthrough_src)
          *result = new PropPassthrough((*result).AsClip(), prop_passthrough_src, threadEnv.get());
        // prop_entries_to_inject was resolved before InstantiateFilter(); undefined entries are
        // ones where capture-from-param failed (no matching named arg) and are skipped here.
        if (prop_entries_to_inject != nullptr) {
          for (const auto& entry : *prop_entries_to_inject) {
            if (entry.key.empty()) continue;        // conditional entry: param did not match
            if (!entry.value.Defined()) continue;   // capture-from-param: no named arg matched
            const char* saved_key = threadEnv->SaveString(entry.key.c_str());
            AVSValue prop_args[4] = { *result, AVSValue(saved_key), entry.value, AVSValue(entry.mode) };
            *result = SetProperty::Create(AVSValue(prop_args, 4), (void*)0, threadEnv.get());
          }
        }
      }

    } // if (fret.IsClip())
    else
    {
      *result = std::move(fret);
    }

    // static device check
    // this is not enough to check all dependencies but much helpful to users
    if ((*result).IsClip()) {
      auto last = (argbase == 0) ? implicit_last : AVSValue();
      CheckChildDeviceTypes((*result).AsClip(), name, last, args, arg_names, threadEnv.get());
    }

    // filter graph
    if (graphAnalysisEnable && (*result).IsClip()) {
      auto last = (argbase == 0) ? implicit_last : AVSValue();
      *result = new FilterGraphNode((*result).AsClip(), f->name, last, args, arg_names, threadEnv.get());
    }

#ifdef _DEBUG
    if (PrevFrontCache != FrontCache && FrontCache != NULL) // cache registering swaps frontcache to the current
    {
      std::string real_function_name = name;
      if (!cache_guard_called) {
        real_function_name = "Unknow_Function_Invoked_By_No-Op_" + real_function_name + "_Create";
        _RPT2(0, "ScriptEnvironment::Invoke nearEnd: FrontCache altered, (but no direct AvsCache call) FuncName=%s  cache_id=%p\r\n", real_function_name.c_str(), (void*)FrontCache);
      }
      else {
        _RPT2(0, "ScriptEnvironment::Invoke nearEnd: FrontCache altered. FuncName=%s  cache_id=%p\r\n", real_function_name.c_str(), (void*)FrontCache);
      }
      FrontCache->FuncName = real_function_name; // helps debugging. See also in cache.cpp
    }
    _RPT1(0, "ScriptEnvironment::Invoke done %s\r\n", name);
#endif
  }

  return true;
}


bool ScriptEnvironment::FunctionExists(const char* name)
{
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);

  // Look among variable table
  AVSValue result;
  if (threadEnv->GetVarTry(name, &result)) {
    if (result.IsFunction()) {
      return true;
    }
  }

  // Look among internal functions
  if (InternalFunctionExists(name))
    return true;

  // Look among plugin functions
  if (plugin_manager->FunctionExists(name))
    return true;

  // Uhh... maybe if we load the plugins we'll have the function
  if (!plugin_manager->HasAutoloadExecuted())
  {
    plugin_manager->AutoloadPlugins();
    return this->FunctionExists(name);
  }

  return false;
}

bool ScriptEnvironment::PluginFunctionExists(const char* name)
{
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
  return plugin_manager->FunctionExists(name);
}

bool ScriptEnvironment::InternalFunctionExists(const char* name)
{
  for (int i = 0; i < sizeof(builtin_functions)/sizeof(builtin_functions[0]); ++i)
    for (const AVSFunction* j = builtin_functions[i]; !j->empty(); ++j)
      if (streqi(j->name, name))
        return true;

  return false;
}

void ScriptEnvironment::BitBlt(BYTE* dstp, int dst_pitch, const BYTE* srcp, int src_pitch, int row_size, int height) {
  if (height<0)
    ThrowError("Filter Error: Attempting to blit an image with negative height.");
  if (row_size<0)
    ThrowError("Filter Error: Attempting to blit an image with negative row size.");
  ::BitBlt(dstp, dst_pitch, srcp, src_pitch, row_size, height);
}

void ScriptEnvironment::ThrowError(const char* fmt, ...)
{
  va_list val;
  va_start(val, fmt);
  threadEnv->VThrowError(fmt, val);
  va_end(val);
}

void ScriptEnvironment::VThrowError(const char* fmt, va_list va)
{
  threadEnv->VThrowError(fmt, va);
}

// since IF V8 it moved from IScriptEnvironment2 to IScriptEnvironment
PVideoFrame ScriptEnvironment::SubframePlanarA(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV, int rel_offsetA)
{
  return SubframePlanar(src, rel_offset, new_pitch, new_row_size, new_height, rel_offsetU, rel_offsetV, new_pitchUV, rel_offsetA);
}

bool ScriptEnvironment::MakePropertyWritable(PVideoFrame* pvf)
{
  const PVideoFrame& vf = *pvf;

  // If the frame is already writable, do nothing.
  if (vf->IsPropertyWritable())
    return false;

  // Otherwise, allocate a new frame (using Subframe)
  // Thus we avoid the frame-content copy overhead and still get a new frame with its unique frameprop
  VideoFrame *dst;
  if (vf->GetPitch(PLANAR_A)) {
    // planar + alpha
    dst = vf->Subframe(0, vf->GetPitch(), vf->GetRowSize(), vf->GetHeight(), 0, 0, vf->GetPitch(PLANAR_U), 0);
  }
  else if (vf->GetPitch(PLANAR_U)) {
    // planar
    dst = vf->Subframe(0, vf->GetPitch(), vf->GetRowSize(), vf->GetHeight(), 0, 0, vf->GetPitch(PLANAR_U));
  }
  else {
    // single plane
    dst = vf->Subframe(0, vf->GetPitch(), vf->GetRowSize(), vf->GetHeight());
  }

  const AVSMap& avsmap = vf->getConstProperties();
  if (propNumKeys(&avsmap) > 0)
    dst->setProperties(avsmap);

  size_t vfb_size = vf->GetFrameBuffer()->GetDataSize();

  // vector and maps needs locking!
  std::unique_lock<std::recursive_mutex> env_lock(memory_mutex);
  assert(dst != NULL);

  RegisterSubFrameInRegistry(vfb_size, vf->GetFrameBuffer(), dst);

  *pvf = dst;
  return true;
}

// since IF V8 frame property helpers are part of IScriptEnvironment
void ScriptEnvironment::copyFrameProps(const PVideoFrame& src, PVideoFrame& dst)
{
  dst->setProperties(src->getProperties());
}

// frame properties support
// core imported from VapourSynth
// from vsapi.cpp
const AVSMap* ScriptEnvironment::getFramePropsRO(const PVideoFrame& frame) AVS_NOEXCEPT {
  assert(frame);
  return &(frame->getConstProperties());
}

AVSMap* ScriptEnvironment::getFramePropsRW(PVideoFrame &frame) AVS_NOEXCEPT {
  assert(frame);
  return &(frame->getProperties());
}

int ScriptEnvironment::propNumKeys(const AVSMap* map) AVS_NOEXCEPT {
  assert(map);
  return static_cast<int>(map->size());
}

const char* ScriptEnvironment::propGetKey(const AVSMap* map, int index) AVS_NOEXCEPT {
  assert(map);
  if (index < 0 || static_cast<size_t>(index) >= map->size())
    ThrowError(("propGetKey: Out of bounds index " + std::to_string(index) + " passed. Valid range: [0," + std::to_string(map->size() - 1) + "]").c_str());

  return map->key(index);
}

// _ColorRange is the old name of _Range: only _Range is stored, and listed as a key. Both names reach it with any
// value type, integers are flipped between the two numberings when they are read or written as _ColorRange.
static bool prop_key_is_ColorRange(const char* key) {
  return strcmp(key, "_ColorRange") == 0;
}

static const char* prop_stored_key(const char* key) {
  return prop_key_is_ColorRange(key) ? "_Range" : key;
}

int ScriptEnvironment::propNumElements(const AVSMap* map, const char* key) AVS_NOEXCEPT {
  assert(map && key);
  VSArrayBase* val = map->find(prop_stored_key(key));
  return val ? static_cast<int>(val->size()) : -1;
}

char ScriptEnvironment::propGetType(const AVSMap* map, const char* key) AVS_NOEXCEPT {
  assert(map && key);
  const char a[] = { 'u', 'i', 'f', 's', 'm', 'c', '?', 'v', '?' };
  /*
    u PROPERTYTYPE_UNSET = 0, // ptUnset = 0,
    i PROPERTYTYPE_INT = 1, // ptInt = 1,
    f PROPERTYTYPE_FLOAT = 2, //  ptFloat = 2,
    s PROPERTYTYPE_DATA = 3, // ptData = 3,
    m //  ptFunction = 4,
    c PROPERTYTYPE_CLIP = 5, // ptVideoNode = 5,
    ? //  ptAudioNode = 6,
    v PROPERTYTYPE_FRAME = 7, //  ptVideoFrame = 7,
    ? //  ptAudioFrame = 8
  */
  VSArrayBase* val = map->find(prop_stored_key(key));
  return val ? a[val->type()] : 'u';
}

int ScriptEnvironment::propDeleteKey(AVSMap* map, const char* key) AVS_NOEXCEPT {
  assert(map && key);
  return map->erase(prop_stored_key(key));
}

// Failed read: reports through *error; with NULL error it throws AvisynthError (VapourSynth: fatal error).
// Not noexcept, nor are the propGetXXX callers passing the caller's error, so the exception reaches
// the plugin (C API: avs_get_error) instead of std::terminate.
static VSArrayBase* propGetShared(const AVSMap* map, const char* key, int index, int* error, AVSPropertyType propType, ScriptEnvironment *env) {
  assert(map && key && index >= 0);

  if (error)
    *error = AVSGetPropErrors::GETPROPERROR_SUCCESS; // peSuccess;

  if (map->hasError()) {
    if (error)
      *error = AVSGetPropErrors::GETPROPERROR_ERROR; // peError;
    else
      env->ThrowError(("Property read unsuccessful on map with error set but no error output: " + std::string(key)).c_str());
    return nullptr;
  }

  VSArrayBase* arr = map->find(prop_stored_key(key));

  if (!arr) {
    if (error)
      *error = AVSGetPropErrors::GETPROPERROR_UNSET; // peUnset;
    else
      env->ThrowError(("Property read unsuccessful due to missing key but no error output: " + std::string(key)).c_str());
    return nullptr;
  }

  if (index < 0 || index >= static_cast<int>(arr->size())) {
    if (error)
      *error = AVSGetPropErrors::GETPROPERROR_INDEX; // peIndex;
    else
      env->ThrowError(("Property read unsuccessful due to out of bounds index but no error output: " + std::string(key)).c_str());
    return nullptr;
  }

  if (arr->type() != propType) {
    if (error)
      *error = AVSGetPropErrors::GETPROPERROR_TYPE; // peType;
    else
      env->ThrowError(("Property read unsuccessful due to wrong type but no error output: " + std::string(key)).c_str());
    return nullptr;
  }

  return arr;
}

int64_t ScriptEnvironment::propGetInt(const AVSMap* map, const char* key, int index, int* error) {
  VSArrayBase* arr = propGetShared(map, key, index, error, AVSPropertyType::PROPERTYTYPE_INT, this); //  ptInt
  if (arr) {
    const int64_t value = reinterpret_cast<const VSIntArray*>(arr)->at(index);
    return prop_key_is_ColorRange(key) ? range_value_flip(value) : value;
  }
  else
    return 0;
}

int ScriptEnvironment::propGetIntSaturated(const AVSMap* map, const char* key, int index, int* error) AVS_NOEXCEPT {
  int internalError = 0;
  int64_t value = propGetInt(map, key, index, &internalError);

  if (error) {
    *error = internalError;
  }

  if (internalError == 0) {
    if (value > std::numeric_limits<int>::max()) {
      return std::numeric_limits<int>::max();
    }
    if (value < std::numeric_limits<int>::min()) {
      return std::numeric_limits<int>::min();
    }
  }

  return static_cast<int>(value);
}

double ScriptEnvironment::propGetFloat(const AVSMap* map, const char* key, int index, int* error) {
  VSArrayBase* arr = propGetShared(map, key, index, error, AVSPropertyType::PROPERTYTYPE_FLOAT, this); // ptFloat
  if (arr)
    return reinterpret_cast<const VSFloatArray*>(arr)->at(index);
  else
    return 0;
}

float ScriptEnvironment::propGetFloatSaturated(const AVSMap* map, const char* key, int index, int* error) AVS_NOEXCEPT {
  int internalError = 0;
  double value = propGetFloat(map, key, index, &internalError);

  if (error) {
    *error = internalError;
  }

  if (internalError == 0) {
    if (std::isnan(value)) {
      return std::numeric_limits<float>::quiet_NaN();
    }
    if (value > std::numeric_limits<float>::max()) {
      return std::numeric_limits<float>::max();
    }
    if (value < -std::numeric_limits<float>::max()) {
      return -std::numeric_limits<float>::max();
    }
  }

  return static_cast<float>(value);
}

const char* ScriptEnvironment::propGetData(const AVSMap* map, const char* key, int index, int* error) {
  VSArrayBase* arr = propGetShared(map, key, index, error, AVSPropertyType::PROPERTYTYPE_DATA, this); // ptData
  if (arr)
    return reinterpret_cast<const VSDataArray*>(arr)->at(index).data.c_str();
  else
    return nullptr;
}

int ScriptEnvironment::propGetDataSize(const AVSMap* map, const char* key, int index, int* error) {
  VSArrayBase* arr = propGetShared(map, key, index, error, AVSPropertyType::PROPERTYTYPE_DATA, this); // ptData
  if (arr)
    return static_cast<int>(reinterpret_cast<const VSDataArray*>(arr)->at(index).data.size());
  else
    return -1;
}

int ScriptEnvironment::propGetDataTypeHint(const AVSMap* map, const char* key, int index, int* error) {
  VSArrayBase* arr = propGetShared(map, key, index, error, AVSPropertyType::PROPERTYTYPE_DATA, this); // ptData
  if (arr)
    return reinterpret_cast<const VSDataArray*>(arr)->at(index).typeHint;
  else
    return AVSPropDataTypeHint::PROPDATATYPEHINT_UNKNOWN; // dtUnknown;
}

PClip ScriptEnvironment::propGetClip(const AVSMap* map, const char* key, int index, int* error) {
  // single lookup: no VapourSynth-like dummy error, AVS has no separate audio node
  VSArrayBase* arr = propGetShared(map, key, index, error, AVSPropertyType::PROPERTYTYPE_CLIP, this); // ptVideoNode
  if (arr) {
    // PClip itself is reference counted
    PClip ref = reinterpret_cast<VSVideoNodeArray*>(arr)->at(index);
    return ref;
  }
  else {
    // no separate audio node in AVS
    return nullptr;
  }
}

const PVideoFrame ScriptEnvironment::propGetFrame(const AVSMap* map, const char* key, int index, int* error) {
  // PVideoFrame itself is reference counted
  // single lookup: no VapourSynth-like dummy error, AVS has no separate audio frame
  VSArrayBase* arr = propGetShared(map, key, index, error, AVSPropertyType::PROPERTYTYPE_FRAME, this); //  ptVideoFrame
  if (arr) {
    PVideoFrame ref = reinterpret_cast<VSVideoFrameArray*>(arr)->at(index);
    return ref;
  }
  else {
    // no separate audio frame in AVS
    return nullptr;
  }
}

static bool isValidVSMapKey(const std::string& s) {
  size_t len = s.length();
  if (!len)
    return false;

  if (!isAlphaUnderscore(s[0]))
    return false;
  for (size_t i = 1; i < len; i++)
    if (!isAlphaNumUnderscore(s[i]))
      return false;
  return true;
}

static int mapSetEmpty(AVSMap* map, const char* key, int type) AVS_NOEXCEPT {
  assert(map && key);
  if (!isValidVSMapKey(key))
    return 1;

  std::string skey = key;
  if (map->find(skey))
    return 1;

  switch (type) {
  case AVSPropertyType::PROPERTYTYPE_INT: // ptInt:
    map->insert(key, new VSIntArray);
    break;
  case AVSPropertyType::PROPERTYTYPE_FLOAT: // ptFloat:
    map->insert(key, new VSFloatArray);
    break;
  case AVSPropertyType::PROPERTYTYPE_DATA: // ptData:
    map->insert(key, new VSDataArray);
    break;
  case AVSPropertyType::PROPERTYTYPE_CLIP: // ptVideoNode:
    map->insert(key, new VSVideoNodeArray);
    break;
  /*
  case ptAudioNode:
    map->insert(key, new VSAudioNodeArray);
    break;
  */
  case AVSPropertyType::PROPERTYTYPE_FRAME: // ptVideoFrame:
    map->insert(key, new VSVideoFrameArray);
    break;
  /*
  case ptAudioFrame:
    map->insert(key, new VSAudioFrameArray);
    break;
  */
  /*
  case AVSPropertyType::PROPERTYTYPE_FUNCTION: // ptFunction:
    map->insert(key, new VSFunctionArray);
    break;
  */
  default:
    return 1;
  }
  return 0;
}

template<typename T, AVSPropertyType propType>
bool propSetShared(AVSMap* map, const char* key, const T& val, int append, ScriptEnvironment *env) {
  assert(map && key);
  if (append != AVSPropAppendMode::PROPAPPENDMODE_REPLACE && 
      append != AVSPropAppendMode::PROPAPPENDMODE_APPEND && 
      append != AVSPropAppendMode::PROPAPPENDMODE_TOUCH) // in VS4 this mode was dropped
    env->ThrowError("Invalid prop append mode given when setting key '%s'", key);

  if (!isValidVSMapKey(key))
    return false;
  key = prop_stored_key(key);
  std::string skey = key;

  if (append == AVSPropAppendMode::PROPAPPENDMODE_REPLACE) {
    VSArray<T, propType>* v = new VSArray<T, propType>();
    v->push_back(val);
    map->insert(key, v);
    return true;
  }
  else if (append == AVSPropAppendMode::PROPAPPENDMODE_APPEND) {
    VSArrayBase* arr = map->find(skey);
    if (arr && arr->type() == propType) {
      arr = map->detach(skey);
      reinterpret_cast<VSArray<T, propType>*>(arr)->push_back(val);
      return true;
    }
    else if (arr) {
      return false;
    }
    else {
      VSArray<T, propType>* v = new VSArray<T, propType>();
      v->push_back(val);
      map->insert(key, v);
      return true;
    }
  }
  else /* if (append == vs3::paTouch) */ {
    return !mapSetEmpty(map, key, propType);
  }
}


int ScriptEnvironment::propSetInt(AVSMap* map, const char* key, int64_t i, int append) AVS_NOEXCEPT {
  if (prop_key_is_ColorRange(key))
    i = range_value_flip(i);
  return !propSetShared<int64_t, AVSPropertyType::PROPERTYTYPE_INT>(map, key, i, append, this); // ptInt
}

int ScriptEnvironment::propSetFloat(AVSMap* map, const char* key, double d, int append) AVS_NOEXCEPT {
  return !propSetShared<double, AVSPropertyType::PROPERTYTYPE_FLOAT>(map, key, d, append, this); // ptFloat
}

// Unlike VS API4, Avisynth must maintain old function name, and introduce propSetDataH
int ScriptEnvironment::propSetData(AVSMap* map, const char* key, const char* d, int length, int append) AVS_NOEXCEPT {
  return propSetDataH(map, key, d, length, AVSPropDataTypeHint::PROPDATATYPEHINT_UNKNOWN, append); // dtUnknown
}

// v11
int ScriptEnvironment::propSetDataH(AVSMap* map, const char* key, const char* d, int length, int type, int append) AVS_NOEXCEPT {
  return !propSetShared<VSMapData, AVSPropertyType::PROPERTYTYPE_DATA>(map, key, { static_cast<AVSPropDataTypeHint>(type), (length >= 0) ? std::string(d, length) : std::string(d) }, append, this);
}

int ScriptEnvironment::propSetClip(AVSMap* map, const char* key, PClip& clip, int append) AVS_NOEXCEPT {
  return !propSetShared<PClip, AVSPropertyType::PROPERTYTYPE_CLIP>(map, key, clip, append, this); // ptVideoNode
}

int ScriptEnvironment::propSetFrame(AVSMap* map, const char* key, const PVideoFrame &frame, int append) AVS_NOEXCEPT {
  return !propSetShared<PVideoFrame, AVSPropertyType::PROPERTYTYPE_FRAME>(map, key, frame, append, this); // ptVideoFrame
}

const int64_t* ScriptEnvironment::propGetIntArray(const AVSMap* map, const char* key, int* error) {
  const VSArrayBase* arr = propGetShared(map, key, 0, error, AVSPropertyType::PROPERTYTYPE_INT, this);
  if (arr) {
    const VSIntArray* intArr = reinterpret_cast<const VSIntArray*>(arr);
    // The map holds _Range values, a flipped single value is a constant here. An array is not a valid range:
    // there is no place for its flipped copy, no thread_local (XP_TLS), so it is returned as held. propGetInt flips.
    static constexpr int64_t flipped_single[2] = { 1, 0 };
    if (prop_key_is_ColorRange(key) && intArr->size() == 1 && (intArr->at(0) == 0 || intArr->at(0) == 1))
      return &flipped_single[intArr->at(0)];
    return intArr->getDataPointer();
  }
  else {
    return nullptr;
  }
}

const double* ScriptEnvironment::propGetFloatArray(const AVSMap* map, const char* key, int* error) {
  const VSArrayBase* arr = propGetShared(map, key, 0, error, AVSPropertyType::PROPERTYTYPE_FLOAT, this);
  if (arr) {
    return reinterpret_cast<const VSFloatArray*>(arr)->getDataPointer();
  }
  else {
    return nullptr;
  }
}

int ScriptEnvironment::propSetIntArray(AVSMap* map, const char* key, const int64_t* i, int size) AVS_NOEXCEPT {
  assert(map && key && size >= 0);
  if (size < 0)
    return 1;
  if (!isValidVSMapKey(key))
    return 1;
  if (prop_key_is_ColorRange(key)) {
    std::vector<int64_t> flipped(size);
    for (int j = 0; j < size; j++)
      flipped[j] = range_value_flip(i[j]);
    map->insert(prop_stored_key(key), new VSIntArray(flipped.data(), size));
    return 0;
  }
  map->insert(key, new VSIntArray(i, size));
  return 0;
}

 int ScriptEnvironment::propSetFloatArray(AVSMap* map, const char* key, const double* d, int size) AVS_NOEXCEPT {
   assert(map && key && size >= 0);
   if (size < 0)
     return 1;
   if (!isValidVSMapKey(key))
     return 1;
   map->insert(prop_stored_key(key), new VSFloatArray(d, size));
   return 0;
 }

AVSMap* ScriptEnvironment::createMap() AVS_NOEXCEPT {
  return new AVSMap();
}

void ScriptEnvironment::freeMap(AVSMap* map) AVS_NOEXCEPT {
  delete map;
}

void ScriptEnvironment::clearMap(AVSMap* map) AVS_NOEXCEPT {
  assert(map);
  map->clear();
}
// end of frame prop support functions

PDevice ScriptEnvironment::GetDevice(AvsDeviceType device_type, int device_index) const
{
  return Devices->GetDevice(device_type, device_index);
}

int ScriptEnvironment::SetMemoryMax(AvsDeviceType type, int index, int mem)
{
  return Devices->GetDevice(type, index)->SetMemoryMax(mem);
}

bool ScriptEnvironment::AcquireGlobalLock(const char* name)
{
  if (!name) return false;
  std::string lock_name(name);
  std::mutex& mtx = GlobalLockManager::get_mutex(lock_name);
  mtx.lock(); // Blocks until lock is acquired.
  GlobalLockManager::acquire_lock_for_env(lock_name, this); // Track for cleanup.
  return true;
}

void ScriptEnvironment::ReleaseGlobalLock(const char* name)
{
  if (!name) return;
  std::string lock_name(name);
  std::mutex& mtx = GlobalLockManager::get_mutex(lock_name);
  GlobalLockManager::release_lock_for_env(lock_name, this); // Untrack.
  mtx.unlock();
}

PVideoFrame ScriptEnvironment::GetOnDeviceFrame(const PVideoFrame& src, Device* device)
{
  typedef int diff_t;

  size_t srchead = GetFrameHead(src);

  // make space for alignment
  size_t size = GetFrameTail(src) - srchead;

  VideoFrame *res = GetNewFrame(size, frame_align - 1, device);

  const diff_t offset = (diff_t)(AlignPointer(res->vfb->GetWritePtr(), frame_align) - res->vfb->GetWritePtr()); // first line offset for proper alignment
  const diff_t diff = offset - (diff_t)srchead;

  res->offset = src->offset + diff;
  res->pitch = src->pitch;
  res->row_size = src->row_size;
  res->height = src->height;

  res->offsetU = src->pitchUV ? (src->offsetU + diff) : res->offset;
  res->offsetV = src->pitchUV ? (src->offsetV + diff) : res->offset;
  res->pitchUV = src->pitchUV;
  res->row_sizeUV = src->row_sizeUV;
  res->heightUV = src->heightUV;

  res->offsetA = src->pitchA ? (src->offsetA + diff) : 0;
  res->pitchA = src->pitchA;
  res->row_sizeA = src->row_sizeA;

  res->pixel_type = src->pixel_type;

  *res->properties = *src->properties;

  return PVideoFrame(res);
}


ThreadPool* ScriptEnvironment::NewThreadPool(size_t nThreads)
{
  // Creates threads with threadIDs (which envI->GetThreadId() is returning) starting from 
  // (nTotalThreads+0) to (nTotalThreads+nThreads-1)
  ThreadPool* pool = new ThreadPool(nThreads, nTotalThreads, threadEnv.get());
  ThreadPoolRegistry.emplace_back(pool);

  nTotalThreads += nThreads;

  // TotalThreads: 1
  //*Prefetch(3)
  // added threads are 3, threadids: 1+0,1+1,1+2 (1,2,3)
  // TotalThreads = 4 from now
  // MaxFilterInstances -> 3->rounded up to 4 (next power of two). Number of instantiations
  // ChildFilter[0..3] (size = MaxFilterInstances)
  // GetThreadID & (4-1) = GetThreadID & 3
  // ThreadID 1,2,3 will map to ChildFilter[x] where x is 1,2,3

  // TotalThreads: 4
  //*Prefetch(6)
  // added threads are 6, threadids: 4+0,4+1,4+2,4+3,4+4,4+5 (4,5,6,7,8,9)
  // TotalThreads = 10 from now
  // MaxFilterInstances -> 6->rounded up to 8 (next power of two). Number of instantiations
  // ChildFilter[0..7] (size = MaxFilterInstances)
  // GetThreadID & (8-1) = GetThreadID & 7
  // ThreadID 4,5,6,7,8,9 will map to ChildFilter[x] where x is 4,5,6,7,0,1

  // TotalThreads: 10
  //*Prefetch(3)
  // added threads are 3, threadids: 10+0,10+1,10+2  (10,11,12)
  // TotalThreads = 13 from now
  // MaxFilterInstances -> 3->rounded up to 4 (next power of two). Number of instantiations
  // ChildFilter[0..3] (size = MaxFilterInstances)
  // GetThreadID & (4-1) = GetThreadID & 3
  // ThreadID 10,11,12 will map to ChildFilter[x] where x is 2,3,0

  // PF remark: this is not too memory friendly, because the excessive numbers of MT_MULTI_INSTANCE filters
  // Prefetch(3) will create 4 instances
  // Prefetch(4) will create 8 instances
  // Prefetch(9) will still create 16 instances, of which 7 is not accessed at all

  nMaxFilterInstances = nThreads; // really n/a
  // AEP_FILTERCHAIN_THREADS environment property ID returns this value. Unlikely if someone used it
  // for meaningful purposes.
  // Avisynth does not use that internally, and called from a filter preceesing another Prefetch,
  // only the last Prefetch's value is effectively returned, belonging to the actual 'env'.

  // Since this method basically enables MT operation,
  // upgrade all MTGuards to MT-mode.
  // iterates through all filters in the chain, even is an earlier Prefetch has set the MT threads earlier
  for (MTGuard* guard : MTGuardRegistry)
  {
    if (guard != NULL)
      guard->EnableMT(nThreads);
  }

  return pool;
}

void ScriptEnvironment::SetDeviceOpt(DeviceOpt opt, int val)
{
  Devices->SetDeviceOpt(opt, val, threadEnv.get());
}

void ScriptEnvironment::UpdateFunctionExports(const char* funcName, const char* funcParams, const char *exportVar)
{
  std::unique_lock<std::recursive_mutex> env_lock(plugin_mutex);
  plugin_manager->UpdateFunctionExports(funcName, funcParams, exportVar);
}

extern void ApplyMessage(PVideoFrame* frame, const VideoInfo& vi,
  const char* message, int size, int textcolor, int halocolor, int bgcolor,
  IScriptEnvironment* env);

extern void ApplyMessageEx(PVideoFrame* frame, const VideoInfo& vi,
  const char* message, int size, int textcolor, int halocolor, int bgcolor, bool utf8,
  IScriptEnvironment* env);

const AVS_Linkage* ScriptEnvironment::GetAVSLinkage() {
#ifdef AVS_WINDOWS
  extern const AVS_Linkage* const AVS_linkage; // In interface.cpp
#else
  extern const AVS_Linkage* AVS_linkage; // In interface.cpp, not const on POSIX
#endif

  return AVS_linkage;
}

void ScriptEnvironment::ApplyMessageEx(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size, int textcolor, int halocolor, int bgcolor, bool utf8)
{
#ifdef ENABLE_CUDA
  if ((*frame)->GetDevice()->device_type == DEV_TYPE_CUDA) {
    // if frame is CUDA frame, copy to CPU and apply
    PVideoFrame copy = GetOnDeviceFrame(*frame, Devices->GetCPUDevice());
    CopyCUDAFrame(copy, *frame, threadEnv.get(), true);
    ::ApplyMessageEx(&copy, vi, message, size, textcolor, halocolor, bgcolor, utf8, threadEnv.get());
    CopyCUDAFrame(*frame, copy, threadEnv.get(), true);
  }
  else
#endif
  {
    ::ApplyMessageEx(frame, vi, message, size, textcolor, halocolor, bgcolor, utf8, threadEnv.get());
  }
}

void ScriptEnvironment::ApplyMessage(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size, int textcolor, int halocolor, int bgcolor)
{
  ApplyMessageEx(frame, vi, message, size, textcolor, halocolor, bgcolor, false /* utf8 */);
}

void ScriptEnvironment::DeleteScriptEnvironment() {
  // Provide a method to delete this ScriptEnvironment in
  // the same malloc context in which it was created below.
  delete this;
}


AVSC_API(IScriptEnvironment*, CreateScriptEnvironment)(int version) {
  return CreateScriptEnvironment2(version);
}

// Can be called from C interface create_script_environment with specially marking the C interface source
IScriptEnvironment2* CreateScriptEnvironment2_internal(int version, bool fromAvs25, bool fromC)
{
  /* Some plugins use OpenMP. But OMP threads do not exit immediately
  * after all work is exhausted, and keep spinning for a small amount
  * of time waiting for new jobs. If we unload the OMP DLL (indirectly
  * by unloading its plugin that started it) while its threads are
  * running, the sky comes crashing down. This results in crashes
  * from OMP plugins if the IScriptEnvironment is destructed shortly
  * after a GetFrame() call.
  *
  * OMP_WAIT_POLICY=passive changes the behavior of OMP thread pools
  * to shut down immediately instead of continuing to spin.
  * This solves our problem at the cost of some performance.
  */
#ifdef AVS_WINDOWS
  _putenv("OMP_WAIT_POLICY=passive");
#endif

  // When a CPP plugin explicitely requests avs2.5 interface
  if (fromAvs25) {
    auto IEnv25 = (new ScriptEnvironment())->GetMainThreadEnv()->GetEnv25();
    // return a disguised IScriptEnvironment_Avs25
    return reinterpret_cast<IScriptEnvironment2*>(IEnv25);
  }
  else if (fromC && version < 11) {
    // V11 supports 64 bit data types; no difference in IScriptEnvironment
    auto IEnvPreV11C = (new ScriptEnvironment())->GetMainThreadEnv()->GetEnvPreV11C();
    // return a disguised IScriptEnvironment_AvsC
    return reinterpret_cast<IScriptEnvironment2*>(IEnvPreV11C);
  }
  else if (version <= AVISYNTH_INTERFACE_VERSION)
    return (new ScriptEnvironment())->GetMainThreadEnv();
  else
    return NULL;
}

AVSC_API(IScriptEnvironment2*, CreateScriptEnvironment2)(int version)
{
  if (version <= AVISYNTH_CLASSIC_INTERFACE_VERSION_25)
    return CreateScriptEnvironment2_internal(version, true, false); // avs 2.5, non-C
  else if (version <= AVISYNTH_INTERFACE_VERSION)
    return CreateScriptEnvironment2_internal(version, false, false); // modern avs, non-C

  return nullptr;

}

///////////////

