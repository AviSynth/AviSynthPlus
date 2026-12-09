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

#ifndef __Cache_H__
#define __Cache_H__

#include <avisynth.h>
#include <mutex>
#include <vector>
#include <string>

struct CachePimpl;
class InternalEnvironment;

class AvsCache : public IClip
{
private:

  IScriptEnvironment* Env;
  CachePimpl* _pimpl;
  Device* device;
  std::mutex& CacheGuardMutex; // just reference!

  void FillAudioZeros(void* buf, size_t start_offset, size_t count);

public:
#ifdef _DEBUG
  std::string FuncName = ""; // P.F. Invoked function's name whose queue owns the cache object
#endif
  AvsCache(const PClip& child, Device* device, std::mutex &CacheGuardMutex, InternalEnvironment* env);
  ~AvsCache();
  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env);
  void __stdcall GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env);
  const VideoInfo& __stdcall GetVideoInfo();
  bool __stdcall GetParity(int n);
  int __stdcall SetCacheHints(int cachehints,int frame_range);

  Device* GetDevice() const { return device; }
  // memory pressure (ScriptEnvironment::ShrinkCache) does not take this cache below this many slots
  int GetPressureFloor() const;
  // data size of one frame of this cache, 0 before the first frame
  size_t GetFrameBytes() const;
  // share of SetMemoryMax where memory pressure starts; cache growth uses the same budget
  static double PressureMark();

  static AVSValue __cdecl Create(AVSValue args, void*, IScriptEnvironment* env);
  static bool __stdcall IsCache(const PClip& c);

#ifdef AVS_CACHE_EXPERIMENT
  // Cache growth experiment build only (helper/cache_harness)
  std::string stat_name;
  int stat_id = 0;
  std::string StatLine() const;
#endif
};

class CacheGuard : public IClip
{
private:
  struct CacheHints {
    size_t min, max;
    size_t default_min, default_max;
    CachePolicyHint AudioPolicy, default_AudioPolicy;
    int AudioSize, default_AudioSize;

    CacheHints() :
      min(0), max(std::numeric_limits<size_t>::max()),
      default_min(min), default_max(max),
      AudioPolicy(CACHE_AUDIO), default_AudioPolicy(AudioPolicy),
      AudioSize(0), default_AudioSize(AudioSize)
    { }
  };

  PClip child;
  VideoInfo vi;
  IScriptEnvironment* globalEnv;

  std::vector<std::pair<Device*, PClip>> deviceCaches;
  CacheHints hints;
  mutable std::mutex mutex;

  PClip GetCache(IScriptEnvironment* env_, bool use_child_if_notfound);

  void ApplyHints(int cachehints, int frame_range);

  int GetOrDefault(int cachehints, int frame_range, int def);

public:
  CacheGuard(const PClip& child, const char *name, IScriptEnvironment* env);
  ~CacheGuard();
  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env);
  void __stdcall GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env);
  const VideoInfo& __stdcall GetVideoInfo();
  bool __stdcall GetParity(int n);
  int __stdcall SetCacheHints(int cachehints, int frame_range);

  static AVSValue __cdecl Create(AVSValue args, void*, IScriptEnvironment* env);
  static bool __stdcall IsCache(const PClip& c);

private:
  std::string name;
  enum {
    // Old 2.5 poorly defined cache hints.
    // Reserve values used by 2.5 API
    // Do not use in new filters
    CACHE_25_NOTHING=0,
    CACHE_25_RANGE=1,
    CACHE_25_ALL=2,
    CACHE_25_AUDIO=3,
    CACHE_25_AUDIO_NONE=4,
    CACHE_25_AUDIO_AUTO=5,
  };
};

#endif  // __Cache_H__
