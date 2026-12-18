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

#include "edit.h"
#include "../convert/convert_audio.h"
#include "../core/internal.h"
#include "merge.h"
#include "../convert/convert_float16.h"
#include <climits>
#include <cmath>

#ifdef AVS_WINDOWS
    #include <avs/win.h>
#else
    #include <avs/posix.h>
#endif

#include <avs/minmax.h>
#include <avs/alignment.h>
#include <stdint.h>
#include <utility>
#include <algorithm>
#include <vector>



/********************************************************************
***** Declare index of new filters for Avisynth's filter engine *****
********************************************************************/

enum { FADE_MODE_OUT0, FADE_MODE_OUT, FADE_MODE_OUT2, FADE_MODE_IN0, FADE_MODE_IN, FADE_MODE_IN2, FADE_MODE_IO0, FADE_MODE_IO, FADE_MODE_IO2 };

extern const AVSFunction Edit_filters[] = {
  // Trim, AudioTrim: the order is the overload resolution (first match wins): Trim(c, 0, 10) matches all three
  // ci.. forms, positionally. The classic form must stay first, so here the main form is not the last one.
  { "AudioTrim", BUILTIN_FUNC_PREFIX, "cff[cache]b",          Trim::CreateA, (void*)Trim::Default}, // start time, end time
  { "AudioTrim", BUILTIN_FUNC_PREFIX, "cf[cache]b",           Trim::CreateA, (void*)Trim::Invalid}, // Throw Invalid argument to AudioTrim because 4 parameters expected
  { "AudioTrim", BUILTIN_FUNC_PREFIX, "cf[length]f[cache]b",  Trim::CreateA, (void*)Trim::Length},  // start time, duration
  { "AudioTrim", BUILTIN_FUNC_PREFIX, "cf[end]f[cache]b",     Trim::CreateA, (void*)Trim::End},     // start time, end time
  { "Trim", BUILTIN_FUNC_PREFIX, "cii[pad]b[cache]b",         Trim::Create,  (void*)Trim::Default}, // first frame, last frame[, pad audio]
  { "Trim", BUILTIN_FUNC_PREFIX, "ci[pad]b[cache]b",          Trim::Create,  (void*)Trim::Invalid}, // Throw Invalid argument to Trim because 5 parameters expected
  { "Trim", BUILTIN_FUNC_PREFIX, "ci[length]i[pad]b[cache]b", Trim::Create,  (void*)Trim::Length},  // first frame, frame count[, pad audio]
  { "Trim", BUILTIN_FUNC_PREFIX, "ci[end]i[pad]b[cache]b",    Trim::Create,  (void*)Trim::End},     // first frame, last frame[, pad audio]
  { "FreezeFrame", BUILTIN_FUNC_PREFIX, "ciii", FreezeFrame::Create },           // first frame, last frame, source frame
  { "DeleteFrame", BUILTIN_FUNC_PREFIX, "ci+", DeleteFrame::Create },            // frame #
  { "DuplicateFrame",  BUILTIN_FUNC_PREFIX, "ci+", DuplicateFrame::Create },      // frame #
  // the main form (cc+) is registered last, for $Plugin!<name>!Param$ (hosts); the two do not overlap
  { "UnalignedSplice", BUILTIN_FUNC_PREFIX, "cci", Splice::CreateUnalignedNoCache },    // clips
  { "AlignedSplice", BUILTIN_FUNC_PREFIX, "cci", Splice::CreateAlignedNoCache },        // clips
  { "UnalignedSplice", BUILTIN_FUNC_PREFIX, "cc+", Splice::CreateUnaligned },    // clips
  { "AlignedSplice", BUILTIN_FUNC_PREFIX, "cc+", Splice::CreateAligned },        // clips
  { "Dissolve",   BUILTIN_FUNC_PREFIX, "cc+i[fps]f", Dissolve::Create },           // clips, overlap frames[, fps]
  { "AudioDub",   BUILTIN_FUNC_PREFIX, "cc", AudioDub::Create, (void*)0},          // video src, audio src
  { "AudioDubEx", BUILTIN_FUNC_PREFIX, "cc", AudioDub::Create, (void*)1},        // video! src, audio! src
  { "Reverse",  BUILTIN_FUNC_PREFIX, "c", Reverse::Create },                      // plays backwards
  { "FadeOut0", BUILTIN_FUNC_PREFIX, "ci[color]i[fps]f[color_yuv]i[colors]f+", Create_Fade, (void*)FADE_MODE_OUT0 },
  { "FadeOut",  BUILTIN_FUNC_PREFIX, "ci[color]i[fps]f[color_yuv]i[colors]f+", Create_Fade, (void*)FADE_MODE_OUT },
  { "FadeOut2", BUILTIN_FUNC_PREFIX, "ci[color]i[fps]f[color_yuv]i[colors]f+", Create_Fade, (void*)FADE_MODE_OUT2 },
  { "FadeIn0",  BUILTIN_FUNC_PREFIX, "ci[color]i[fps]f[color_yuv]i[colors]f+", Create_Fade, (void*)FADE_MODE_IN0 },
  { "FadeIn",   BUILTIN_FUNC_PREFIX, "ci[color]i[fps]f[color_yuv]i[colors]f+", Create_Fade, (void*)FADE_MODE_IN },
  { "FadeIn2",  BUILTIN_FUNC_PREFIX, "ci[color]i[fps]f[color_yuv]i[colors]f+", Create_Fade, (void*)FADE_MODE_IN2 },
  { "FadeIO0",  BUILTIN_FUNC_PREFIX, "ci[color]i[fps]f[color_yuv]i[colors]f+", Create_Fade, (void*)FADE_MODE_IO0 },
  { "FadeIO",   BUILTIN_FUNC_PREFIX, "ci[color]i[fps]f[color_yuv]i[colors]f+", Create_Fade, (void*)FADE_MODE_IO },
  { "FadeIO2",  BUILTIN_FUNC_PREFIX, "ci[color]i[fps]f[color_yuv]i[colors]f+", Create_Fade, (void*)FADE_MODE_IO2 },
  { "Loop",     BUILTIN_FUNC_PREFIX, "c[times]i[start]i[end]i", Loop::Create },      // number of loops, first frame, last frames
  { NULL }
};



/******************************
 *******   NonCachedGenericVideoFilter Filter   ******
 ******************************/

NonCachedGenericVideoFilter::NonCachedGenericVideoFilter(PClip _child) :
  GenericVideoFilter(_child)
{
};


int __stdcall NonCachedGenericVideoFilter::SetCacheHints(int cachehints, int frame_range)
{
  switch(cachehints)
  {
    case CACHE_DONT_CACHE_ME:
      return 1;
    case CACHE_GET_MTMODE:
      return MT_NICE_FILTER;

    case CACHE_GET_DEV_TYPE:
      return (child->GetVersion() >= 5) ? child->SetCacheHints(CACHE_GET_DEV_TYPE, 0) : 0;

    default:
      return GenericVideoFilter::SetCacheHints(cachehints, frame_range);
  }
}


/******************************
 *******   AudioTrim Filter   ******
 ******************************/

Trim::Trim(double starttime, double endtime, PClip _child, trim_mode_e mode, bool _cache, IScriptEnvironment* env)
 : GenericVideoFilter(_child), cache(_cache)
{
  int64_t esampleno = 0;

  if (!vi.HasAudio())
    env->ThrowError("AudioTrim: Cannot trim if there is no audio.");

  audio_offset = clamp(int64_t(starttime*vi.audio_samples_per_second + 0.5), (int64_t)0ll, vi.num_audio_samples);

  switch (mode) {
    case Default:
    if (endtime == 0.0)
    esampleno = vi.num_audio_samples;
    else if (endtime < 0.0)
    esampleno = int64_t((starttime-endtime)*vi.audio_samples_per_second + 0.5);
    else
    esampleno = int64_t(endtime*vi.audio_samples_per_second + 0.5);

    break;
  case Length:
    if (endtime < 0.0)
    env->ThrowError("AudioTrim: Length must be >= 0");

    esampleno = int64_t((starttime+endtime)*vi.audio_samples_per_second + 0.5);

    break;
  case End:
    if (endtime < starttime)
    env->ThrowError("AudioTrim: End must be >= Start");

    esampleno = int64_t(endtime*vi.audio_samples_per_second + 0.5);

    break;
  default:
    env->ThrowError("Script error: Invalid arguments to function \"AudioTrim\"");
  }

  if (esampleno > vi.num_audio_samples)
  esampleno = vi.num_audio_samples;

  vi.num_audio_samples = esampleno - audio_offset;

  if (vi.num_audio_samples < 0)
  vi.num_audio_samples = 0;

  firstframe= vi.FramesFromAudioSamples(audio_offset); // Floor

  if (endtime == 0.0 && mode == Default)
  vi.num_frames -= firstframe;
  else
  vi.num_frames = vi.FramesFromAudioSamples(vi.num_audio_samples + vi.AudioSamplesFromFrames(1) - 1); // Ceil

  if (vi.num_frames < 0)
  vi.num_frames = 0;

}


AVSValue __cdecl Trim::CreateA(AVSValue args, void* user_arg, IScriptEnvironment* env)
{
    check_float_params(args, "AudioTrim", { { 1, "start" }, { 2, "end or length" } }, env);
    trim_mode_e mode = (trim_mode_e)size_t(user_arg);
    if (mode == Trim::Invalid)
        env->ThrowError("Script error: Invalid arguments to function \"AudioTrim\"");

    const bool cache = args[3].AsBool(true);

    return new Trim(args[1].AsFloat(), args[2].AsFloat(), args[0].AsClip(), mode, cache, env);
}


/******************************
 *******   Trim Filter   ******
 ******************************/

Trim::Trim(int _firstframe, int _lastframe, bool _padaudio, PClip _child, trim_mode_e mode, bool _cache, IScriptEnvironment* env)
 : GenericVideoFilter(_child), cache(_cache)
{
  int lastframe = 0;

  if (!vi.HasVideo())
    env->ThrowError("Trim: Cannot trim if there is no video.");

  firstframe = clamp(_firstframe, 0, vi.num_frames-1);

  switch (mode) {
    case Default:
    if (_lastframe == 0)
    lastframe = vi.num_frames-1;
    else if (_lastframe < 0)
    lastframe = firstframe - _lastframe - 1;
    else
    lastframe = _lastframe;

    lastframe = clamp(lastframe, firstframe, vi.num_frames-1);

    break;

  case Length:
    if (_lastframe < 0)
    env->ThrowError("Trim: Length must be >= 0");

    lastframe = firstframe + _lastframe - 1;

    if (lastframe > vi.num_frames-1)
      lastframe = vi.num_frames-1;

    break;

  case End:
    if (_lastframe < firstframe)
    env->ThrowError("Trim: End must be >= Start");

    lastframe = _lastframe;

    if (lastframe > vi.num_frames-1)
      lastframe = vi.num_frames-1;

    break;

  default:
    env->ThrowError("Script error: Invalid arguments to function \"Trim\"");
  }

  vi.num_frames = lastframe+1 - firstframe;

  audio_offset = vi.AudioSamplesFromFrames(firstframe);
  if (_padaudio)
    vi.num_audio_samples = vi.AudioSamplesFromFrames(lastframe+1) - audio_offset;
  else {
  int64_t samples;

    if (_lastframe == 0 && mode == Default)
      samples = vi.num_audio_samples;
  else {
    samples = vi.AudioSamplesFromFrames(lastframe+1);
    if (samples > vi.num_audio_samples)
    samples = vi.num_audio_samples;
  }
    if (audio_offset >= samples)
      vi.num_audio_samples = 0;
    else
      vi.num_audio_samples = samples - audio_offset;
  }
}


PVideoFrame Trim::GetFrame(int n, IScriptEnvironment* env)
{
  return child->GetFrame(n+firstframe, env);
}


void __stdcall Trim::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env)
{
  child->GetAudio(buf, start+audio_offset, count, env);
}


bool Trim::GetParity(int n)
{
  return child->GetParity(n+firstframe);
}


AVSValue __cdecl Trim::Create(AVSValue args, void* user_arg, IScriptEnvironment* env)
{
    trim_mode_e mode = (trim_mode_e)size_t(user_arg);

    if (mode == Trim::Invalid)
        env->ThrowError("Script error: Invalid arguments to function \"Trim\"");

    const bool cache = args[4].AsBool(true);

    return new Trim(args[1].AsInt(), args[2].AsInt(), args[3].AsBool(true), args[0].AsClip(), mode, cache, env);
}








/*******************************
 *******   Freeze Frame   ******
 *******************************/

FreezeFrame::FreezeFrame(int _first, int _last, int _source, PClip _child)
 : GenericVideoFilter(_child), first(_first), last(_last), source(_source) {}


PVideoFrame FreezeFrame::GetFrame(int n, IScriptEnvironment* env)
{
  return child->GetFrame((n >= first && n <= last) ? source : n, env);
}


bool FreezeFrame::GetParity(int n)
{
  return child->GetParity((n >= first && n <= last) ? source : n);
}


AVSValue __cdecl FreezeFrame::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  AVS_UNUSED(env);
  return new FreezeFrame(args[1].AsInt(), args[2].AsInt(), args[3].AsInt(), args[0].AsClip());
}


/******************************
 *******   Delete Frame  ******
 ******************************/

DeleteFrame::DeleteFrame(int _frame, PClip _child)
 : GenericVideoFilter(_child), frame(_frame) { --vi.num_frames; }


PVideoFrame DeleteFrame::GetFrame(int n, IScriptEnvironment* env)
{
  return child->GetFrame(n + (n>=frame), env);
}


bool DeleteFrame::GetParity(int n)
{
  return child->GetParity(n + (n>=frame));
}


AVSValue __cdecl DeleteFrame::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  AVS_UNUSED(env);
  // Frame numbers of the source clip; a frame given more than once is deleted once,
  // a number outside the clip is ignored.
  PClip result = args[0].AsClip();
  const int num_frames = result->GetVideoInfo().num_frames;
  std::vector<int> frames;
  for (int i = 0; i < args[1].ArraySize(); ++i) {
    const int f = args[1][i].AsInt();
    if (f >= 0 && f < num_frames)
      frames.push_back(f);
  }
  std::sort(frames.begin(), frames.end());
  frames.erase(std::unique(frames.begin(), frames.end()), frames.end());

  // highest first: a deletion does not move the lower frame numbers
  for (auto it = frames.rbegin(); it != frames.rend(); ++it)
    result = new DeleteFrame(*it, result);
  return result;
}



/*********************************
 *******   Duplicate Frame  ******
 *********************************/

DuplicateFrame::DuplicateFrame(int _frame, PClip _child)
 : GenericVideoFilter(_child), frame(_frame) { ++vi.num_frames; }


PVideoFrame DuplicateFrame::GetFrame(int n, IScriptEnvironment* env)
{
  return child->GetFrame(n - (n>frame), env);
}


bool DuplicateFrame::GetParity(int n)
{
  return child->GetParity(n - (n>frame));
}


AVSValue __cdecl DuplicateFrame::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  AVS_UNUSED(env);
  // Frame numbers of the source clip; a frame given n times is duplicated n times,
  // a number outside the clip is ignored.
  PClip result = args[0].AsClip();
  const int num_frames = result->GetVideoInfo().num_frames;
  std::vector<int> frames;
  for (int i = 0; i < args[1].ArraySize(); ++i) {
    const int f = args[1][i].AsInt();
    if (f >= 0 && f < num_frames)
      frames.push_back(f);
  }
  std::sort(frames.begin(), frames.end());

  // highest first: a duplicate does not move the lower frame numbers
  for (auto it = frames.rbegin(); it != frames.rend(); ++it)
    result = new DuplicateFrame(*it, result);
  return result;
}



/*******************************
 *******   Splice Filter  ******
 *******************************/

Splice::Splice(PClip _child1, PClip _child2, bool realign_sound, bool _passCache, IScriptEnvironment* env)
 : GenericVideoFilter(_child1), child2(_child2), passCache(_passCache)
{
  VideoInfo vi2 = child2->GetVideoInfo();

  if (vi.HasVideo() ^ vi2.HasVideo())
    env->ThrowError("Splice: one clip has video and the other doesn't (not allowed)");
  if (vi.HasAudio() ^ vi2.HasAudio())
    env->ThrowError("Splice: one clip has audio and the other doesn't (not allowed)");


  // Check video
  if (vi.HasVideo()) {
    if (vi.width != vi2.width || vi.height != vi2.height)
      env->ThrowError("Splice: Frame sizes don't match");

    if (!vi.IsSameColorspace(vi2))
      env->ThrowError("Splice: Video formats don't match");

    double fps_v1 = (double)vi.fps_numerator / (double)vi.fps_denominator;
    double fps_v2 = (double)vi2.fps_numerator / (double)vi2.fps_denominator;
    if (fabs(fps_v1-fps_v2) > 0.000001)
      env->ThrowError("Splice: Video framerate doesn't match");
  }

  // Check Audio
  if (vi.HasAudio()) {
    // If sample types do not match they are both converted to float samples to avoid loss of precision.
    child2 = ConvertAudio::Create(child2, vi.SampleType(), SAMPLE_FLOAT);  // Clip 1 is check to be same type as clip 1, if not, convert to float samples.
    vi2 = child2->GetVideoInfo();

    child = ConvertAudio::Create(child, vi2.SampleType(), vi2.SampleType());  // Clip 1 is now be same type as clip 2.
    vi = child->GetVideoInfo();

    if (vi.AudioChannels() != vi2.AudioChannels())
      env->ThrowError("Splice: The number of audio channels doesn't match");

    if (vi.SamplesPerSecond() != vi2.SamplesPerSecond())
      env->ThrowError("Splice: The audio of the two clips have different samplerates! Use SSRC()/ResampleAudio()");
  }

  video_switchover_point = vi.num_frames;

  if (!video_switchover_point)  // We don't have video, so we cannot align sound to frames
    realign_sound = false;

  if (realign_sound)
    audio_switchover_point = vi.AudioSamplesFromFrames(video_switchover_point);
  else
    audio_switchover_point = vi.num_audio_samples;

  vi.num_frames += vi2.num_frames;

  if (vi.num_frames < 0)
    env->ThrowError("Splice: Maximum number of frames exceeded.");

  vi.num_audio_samples = audio_switchover_point + vi2.num_audio_samples;

  child_devs = (GetDeviceTypes(child) & GetDeviceTypes(child2));
}


PVideoFrame Splice::GetFrame(int n, IScriptEnvironment* env)
{
  if (n < video_switchover_point)
    return child->GetFrame(n, env);
  else
    return child2->GetFrame(n - video_switchover_point, env);
}


void Splice::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env)
{
  if (start+count <= audio_switchover_point)
    child->GetAudio(buf, start, count, env);
  else if (start >= audio_switchover_point)
    child2->GetAudio(buf, start - audio_switchover_point, count, env);
  else {
    const int64_t count1 = audio_switchover_point - start;
    child->GetAudio(buf, start, count1, env);
    child2->GetAudio((char*)buf+vi.BytesFromAudioSamples(count1), 0, count-count1, env);
  }
}


bool Splice::GetParity(int n)
{
  if (n < video_switchover_point)
    return child->GetParity(n);
  else
    return child2->GetParity(n - video_switchover_point);
}


int Splice::SetCacheHints(int cachehints,int frame_range)
{
  switch(cachehints)
  {
  case CACHE_DONT_CACHE_ME:
    return 1;
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  case CACHE_GET_DEV_TYPE:
    return child_devs;
  default:
    if (passCache) {
      child2->SetCacheHints(cachehints, frame_range);
      return child->SetCacheHints(cachehints, frame_range);
    }
    break;
  }
  return 0;  // We do not pass cache requests upwards.
}


AVSValue __cdecl Splice::CreateUnaligned(AVSValue args, void*, IScriptEnvironment* env)
{
  PClip result = args[0].AsClip();
  for (int i=0; i<args[1].ArraySize(); ++i)
    result = new Splice(result, args[1][i].AsClip(), false, false, env);
  return result;
}



AVSValue __cdecl Splice::CreateAligned(AVSValue args, void*, IScriptEnvironment* env)
{
  PClip result = args[0].AsClip();
  for (int i=0; i<args[1].ArraySize(); ++i)
    result = new Splice(result, args[1][i].AsClip(), true, false, env);
  return result;
}



AVSValue __cdecl Splice::CreateUnalignedNoCache(AVSValue args, void*, IScriptEnvironment* env)
{
  return new Splice(args[0].AsClip(), args[1].AsClip(), false, true, env);
}

AVSValue __cdecl Splice::CreateAlignedNoCache(AVSValue args, void*, IScriptEnvironment* env)
{
  return new Splice(args[0].AsClip(), args[1].AsClip(), true, true, env);
}









/*********************************
 *******   Dissolve Filter  ******
 *********************************/


AVSValue __cdecl Dissolve::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  check_float_params(args, "Dissolve", { { 3, "fps" } }, env);
  const int overlap = args[2].AsInt();
  const double fps = args[3].AsDblDef(24.0);
  PClip result = args[0].AsClip();
  for (int i=0; i < args[1].ArraySize(); ++i)
    result = new Dissolve(result, args[1][i].AsClip(), overlap, fps, env);
  return result;
}


Dissolve::~Dissolve()
{
  delete[] audbuffer;
  audbuffer = 0;
  audbufsize = 0;
}

Dissolve::Dissolve(PClip _child1, PClip _child2, int _overlap, double fps, IScriptEnvironment* env)
 : GenericVideoFilter(ConvertAudio::Create(_child1,SAMPLE_INT16|SAMPLE_FLOAT,SAMPLE_FLOAT)),
   child2(_child2),
   overlap(_overlap),
   audbuffer(0),
   audbufsize(0)
{
  VideoInfo vi2 = child2->GetVideoInfo();

  if (vi.HasVideo() ^ vi2.HasVideo())
    env->ThrowError("Dissolve: one clip has video and the other doesn't (not allowed)");
  if (vi.HasAudio() ^ vi2.HasAudio())
    env->ThrowError("Dissolve: one clip has audio and the other doesn't (not allowed)");

  if (overlap<0)
    env->ThrowError("Dissolve: Cannot dissolve if overlap is less than zero");

  if (vi.HasAudio()) {
    child2 = ConvertAudio::Create(child2, vi.SampleType(), SAMPLE_FLOAT);  // Clip 1 is check to be same type as clip 1, if not, convert to float samples.
    vi2 = child2->GetVideoInfo();

    child = ConvertAudio::Create(child, vi2.SampleType(), vi2.SampleType());  // Clip 1 is now be same type as clip 2.
    vi = child->GetVideoInfo();

    if (vi.AudioChannels() != vi2.AudioChannels())
      env->ThrowError("Dissolve: The number of audio channels doesn't match");

    if (vi.SamplesPerSecond() != vi2.SamplesPerSecond())
      env->ThrowError("Dissolve: The audio of the two clips have different samplerates! Use SSRC()/ResampleAudio()");
  }

  if (vi.HasVideo()) {
    if (vi.width != vi2.width || vi.height != vi2.height)
      env->ThrowError("Dissolve: frame sizes don't match");
    if (!(vi.IsSameColorspace(vi2)))
      env->ThrowError("Dissolve: video formats don't match");

    pixelsize = vi.ComponentSize(); // AVS16
    bits_per_pixel = vi.BitsPerComponent();

    video_fade_start = vi.num_frames - overlap;
    video_fade_end = vi.num_frames - 1;

    audio_fade_start = vi.AudioSamplesFromFrames(video_fade_start);
    audio_fade_end = vi.AudioSamplesFromFrames(video_fade_end+1)-1;
  }
  else {
  video_fade_start = 0;
  video_fade_end = 0;

  audio_fade_start = vi.num_audio_samples - int64_t(Int32x32To64(vi.SamplesPerSecond(), overlap)/fps+0.5);
  audio_fade_end = vi.num_audio_samples-1;
  }
  audio_overlap = int(audio_fade_end - audio_fade_start);

  if (video_fade_start < 0) video_fade_start= 0;
  if (audio_fade_start < 0) audio_fade_start= 0;

  vi.num_frames = video_fade_start + vi2.num_frames;

  if (vi.num_frames < 0)
    env->ThrowError("Dissolve: Maximum number of frames exceeded.");

  vi.num_audio_samples = audio_fade_start + vi2.num_audio_samples;
}


bool Dissolve::GetParity(int n)
{
  return (n < video_fade_start) ? child->GetParity(n) : child2->GetParity(n - video_fade_start);
}


PVideoFrame Dissolve::GetFrame(int n, IScriptEnvironment* env)
{
  if (n < video_fade_start)
    return child->GetFrame(n, env);
  if (n > video_fade_end)
    return child2->GetFrame(n - video_fade_start, env);

  PVideoFrame a = child->GetFrame(n, env);
  PVideoFrame b = child2->GetFrame(n - video_fade_start, env);

  const double multiplier = n - video_fade_end + overlap;
  float weight = (float)(multiplier / (overlap + 1.0));

  env->MakeWritable(&a);

  const int planes_yuva[4] = { PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A };
  const int planes_ya[2]   = { PLANAR_Y, PLANAR_A };
  const int planes_r[4]    = { PLANAR_G, PLANAR_B, PLANAR_R, PLANAR_A };
  const int *planes;

  int planeCount;
  planeCount = vi.IsPlanar() ? vi.NumComponents() : 1;
  planes = vi.IsYA() ? planes_ya : (!vi.IsPlanar() || vi.IsYUV() || vi.IsYUVA()) ? planes_yuva : planes_r;

  if (vi.IsFloat16()) {
    const int cpuFlags = env->GetCPUFlags();
    if (!twin1 && !twin2) { // the 32 bit float weighted merge on 16 bit float loads / stores (Merge's)
      for (int j = 0; j < planeCount; ++j) {
        const int plane = planes[j];
        get_weighted_merge_float16_fn(cpuFlags)(a->GetWritePtr(plane), b->GetReadPtr(plane), a->GetPitch(plane), b->GetPitch(plane),
          a->GetRowSize(plane) / 2, a->GetHeight(plane), weight);
      }
      return a;
    }
    // Fade: one side is the color clip, its 32 bit float twin is blended with the widened rows of the other
    PVideoFrame t1 = twin1 ? twin1->GetFrame(n, env) : PVideoFrame();
    PVideoFrame t2 = twin2 ? twin2->GetFrame(n - video_fade_start, env) : PVideoFrame();
    weighted_merge_float_fn_t* const merge = get_weighted_merge_float_fn(cpuFlags);
    HalfRows rows(env, vi.width, 2);
    for (int j = 0; j < planeCount; ++j) {
      const int plane = planes[j];
      const int width = a->GetRowSize(plane) / 2;
      for (int y = 0; y < a->GetHeight(plane); y++) {
        BYTE* arow = a->GetWritePtr(plane) + (size_t)y * a->GetPitch(plane);
        float* p1 = rows.row(0);
        if (t1)
          memcpy(p1, t1->GetReadPtr(plane) + (size_t)y * t1->GetPitch(plane), (size_t)width * sizeof(float));
        else
          rows.widen(0, arow, width);
        const BYTE* p2 = t2 ? t2->GetReadPtr(plane) + (size_t)y * t2->GetPitch(plane)
          : reinterpret_cast<const BYTE*>(rows.widen(1, b->GetReadPtr(plane) + (size_t)y * b->GetPitch(plane), width));
        merge(reinterpret_cast<BYTE*>(p1), p2, 0, 0, width, 1, weight);
        rows.store(0, arow, width);
      }
    }
    return a;
  }

  const int bits_per_pixel = vi.BitsPerComponent();
  for (int j = 0; j < planeCount; ++j)
  {
    const int plane = planes[j];
    const BYTE*  b_data = b->GetReadPtr(plane);
    int          b_pitch = b->GetPitch(plane);
    BYTE*        a_data = a->GetWritePtr(plane);
    int          a_pitch = a->GetPitch(plane);
    int          row_size = a->GetRowSize(plane);
    int          height = a->GetHeight(plane);

    const int pixelsize = bits_per_pixel <= 8 ? 1 : (bits_per_pixel == 32 ? 4 : 2);
    const int width = row_size / pixelsize;
    const int cpuFlags = env->GetCPUFlags();
    if (bits_per_pixel == 32) {
      get_weighted_merge_float_fn(cpuFlags)(a_data, b_data, a_pitch, b_pitch, width, height, weight);
    } else {
      const int weight_i = (int)(weight * 32768.0f + 0.5f);
      get_weighted_merge_fn(cpuFlags, weight_i)(a_data, b_data, a_pitch, b_pitch, width, height, weight_i, 32768 - weight_i, bits_per_pixel);
    }
  }
  return a;
}


void Dissolve::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env)
{
  if (start+count <= audio_fade_start) {
    child->GetAudio(buf, start, count, env);
    return;
  }

  if (start > audio_fade_end) {
    child2->GetAudio(buf, start - audio_fade_start, count, env);
    return;
  }

  const size_t bytes = (size_t)vi.BytesFromAudioSamples(count);
  if (audbufsize < bytes) {
    delete[] audbuffer;
    audbuffer = new BYTE[bytes];
    audbufsize = bytes;
  }

  child->GetAudio(buf, start, count, env);
  child2->GetAudio(audbuffer, start - audio_fade_start, count, env);

  if (audio_overlap <= 0) {
    // no dissolve region (overlap 0): the first clip up to audio_fade_start, the second from there,
    // the same as when the request does not span the switchover
    const int64_t count1 = clamp(audio_fade_start - start, (int64_t)0, count);
    const size_t bytes1 = (size_t)vi.BytesFromAudioSamples(count1);
    memcpy((BYTE*)buf + bytes1, audbuffer + bytes1, bytes - bytes1);
    return;
  }

  const int nch = vi.AudioChannels();
  const int countXnch = (int)count*nch;
  const int denominator = audio_overlap;
  int numerator = (int)(audio_fade_end - start);

  if (vi.IsSampleType(SAMPLE_INT16)) {
    short *const a = (short*)buf;
    const short *const b = (short*)audbuffer;

    int i;
  for (i=0; i<countXnch; i+=nch) {
      if (numerator <= 0) {                          // Past end of dissolve
        break;
      }
      else if (numerator < denominator) {            // In dissolve region
        for (int p=0; p < nch; p++)
          a[i+p] = short(b[i+p] + MulDiv(a[i+p]-b[i+p], numerator, denominator));
      }
   // else                                           // Before begining of dissolve
      numerator--;
    }
    const int nchb = (countXnch - i) * sizeof(short);
    memcpy(a+i, b+i, nchb);
    return;
  }

  if (vi.IsSampleType(SAMPLE_FLOAT)) {
    const SFLOAT frdenominator = SFLOAT(1.0/denominator);
    SFLOAT *const a = (SFLOAT*)buf;
    const SFLOAT *const b = (SFLOAT*)audbuffer;

    int i;
  for (i=0; i<countXnch; i+=nch) {
      if (numerator <= 0) {                          // Past end of dissolve
        break;
      }
      else if (numerator < denominator) {            // In dissolve region
        const SFLOAT w = numerator * frdenominator;  // How far into the fade are we?
        for (int p=0; p < nch; p++)
          a[i+p] = b[i+p] + w * (a[i+p]-b[i+p]);
      }
   // else                                           // Before begining of dissolve
      numerator--; // When was a float only worked for N < 2^24
    }
    const int nchb = (countXnch - i) * sizeof(SFLOAT);
    memcpy(a+i, b+i, nchb);
    return;
  }

  env->ThrowError("Dissolve: Wow - this should never happend!");

}









/*********************************
 *******   AudioDub Filter  ******
 *********************************/

AudioDub::AudioDub(PClip child1, PClip child2, int mode, IScriptEnvironment* env)
{
  const VideoInfo& vi1 = child1->GetVideoInfo();
  const VideoInfo& vi2 = child2->GetVideoInfo();
  const VideoInfo *vi_video=0, *vi_audio=0;
  if (mode) { // Unconditionally accept audio and video
  vchild = child1; achild = child2;
  vi_video = &vi1; vi_audio = &vi2;
  }
  else {
  if (vi1.HasVideo() && vi2.HasAudio()) {
    vchild = child1; achild = child2;
    vi_video = &vi1, vi_audio = &vi2;
  } else if (vi2.HasVideo() && vi1.HasAudio()) {
    vchild = child2; achild = child1;
    vi_video = &vi2, vi_audio = &vi1;
  } else {
    env->ThrowError("AudioDub: need an audio and a video track");
  }
  }

  vi = *vi_video;
  vi.audio_samples_per_second = vi_audio->audio_samples_per_second;
  vi.num_audio_samples = vi_audio->num_audio_samples;
  vi.sample_type = vi_audio->sample_type;
  vi.nchannels = vi_audio->nchannels;
  vi.SetChannelMask(vi_audio->IsChannelMaskKnown(), vi_audio->GetChannelMask());
}


const VideoInfo& AudioDub::GetVideoInfo()
{
  return vi;
}


PVideoFrame AudioDub::GetFrame(int n, IScriptEnvironment* env)
{
  return vchild->GetFrame(n, env);
}


bool AudioDub::GetParity(int n)
{
  return vchild->GetParity(n);
}


void AudioDub::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env)
{
  achild->GetAudio(buf, start, count, env);
}

int __stdcall AudioDub::SetCacheHints(int cachehints,int frame_range)
{
  AVS_UNUSED(frame_range);
  switch(cachehints)
  {
  case CACHE_DONT_CACHE_ME:
    return 1;
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  case CACHE_GET_DEV_TYPE:
    return (vchild->GetVersion() >= 5) ? vchild->SetCacheHints(CACHE_GET_DEV_TYPE, 0) : 0;
  default:
    return 0;
  }
}



AVSValue __cdecl AudioDub::Create(AVSValue args, void* mode, IScriptEnvironment* env)
{
  return new AudioDub(args[0].AsClip(), args[1].AsClip(), (int)size_t(mode), env);
}









/*******************************
 *******   Reverse Filter  ******
 *******************************/

Reverse::Reverse(PClip _child) : GenericVideoFilter(_child) {}


PVideoFrame Reverse::GetFrame(int n, IScriptEnvironment* env)
{
  return child->GetFrame(vi.num_frames-n-1, env);
}


bool Reverse::GetParity(int n)
{
  return child->GetParity(vi.num_frames-n-1);
}


void Reverse::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env)
{
  child->GetAudio(buf, vi.num_audio_samples - start - count, count, env);
  const int bytes_per_sample = vi.BytesPerAudioSample(); // includes all channels
  const int bytes_per_channel_sample = vi.BytesPerChannelSample();
  const int nch = vi.AudioChannels();
  uint8_t* buf2 = reinterpret_cast<uint8_t*>(buf);

  switch (bytes_per_channel_sample) {
  case 1: // 8-bit
    for (int64_t i = 0; i < count / 2; ++i) {
      uint8_t* a_ptr = buf2 + i * bytes_per_sample;
      uint8_t* b_ptr = buf2 + (count - 1 - i) * bytes_per_sample;
      for (int c = 0; c < nch; ++c) {
        std::swap(a_ptr[c], b_ptr[c]);
      }
    }
    break;
  case 2: // 16-bit
    for (int64_t i = 0; i < count / 2; ++i) {
      int16_t* a_ptr = reinterpret_cast<int16_t*>(buf2 + i * bytes_per_sample);
      int16_t* b_ptr = reinterpret_cast<int16_t*>(buf2 + (count - 1 - i) * bytes_per_sample);
      for (int c = 0; c < nch; ++c) {
        std::swap(a_ptr[c], b_ptr[c]);
      }
    }
    break;
  case 3: // 24-bit, keep brute force
    for (int64_t i = 0; i < count / 2; ++i) {
      uint8_t* a_ptr = buf2 + i * bytes_per_sample;
      uint8_t* b_ptr = buf2 + (count - 1 - i) * bytes_per_sample;
      for (int c = 0; c < nch; ++c) {
        uint8_t* a_chan = a_ptr + c * 3;
        uint8_t* b_chan = b_ptr + c * 3;
        for (int j = 0; j < 3; ++j) {
          std::swap(a_chan[j], b_chan[j]);
        }
      }
    }
    break;
  case 4: // 32-bit int or float, separate because of swap templates
    if (vi.IsSampleType(SAMPLE_FLOAT)) {
      for (int64_t i = 0; i < count / 2; ++i) {
        float* a_ptr = reinterpret_cast<float*>(buf2 + i * bytes_per_sample);
        float* b_ptr = reinterpret_cast<float*>(buf2 + (count - 1 - i) * bytes_per_sample);
        for (int c = 0; c < nch; ++c) {
          std::swap(a_ptr[c], b_ptr[c]);
        }
      }
    }
    else {
      for (int64_t i = 0; i < count / 2; ++i) {
        int32_t* a_ptr = reinterpret_cast<int32_t*>(buf2 + i * bytes_per_sample);
        int32_t* b_ptr = reinterpret_cast<int32_t*>(buf2 + (count - 1 - i) * bytes_per_sample);
        for (int c = 0; c < nch; ++c) {
          std::swap(a_ptr[c], b_ptr[c]);
        }
      }
    }
    break;
  default: // generic case, no such sample size though
    for (int64_t i = 0; i < count / 2; ++i) {
      uint8_t* a_ptr = buf2 + i * bytes_per_sample;
      uint8_t* b_ptr = buf2 + (count - 1 - i) * bytes_per_sample;
      for (int c = 0; c < nch; ++c) {
        uint8_t* a_chan = a_ptr + c * bytes_per_channel_sample;
        uint8_t* b_chan = b_ptr + c * bytes_per_channel_sample;
        for (int j = 0; j < bytes_per_channel_sample; ++j) {
          std::swap(a_chan[j], b_chan[j]);
        }
      }
    }
    break;
  }
}


AVSValue __cdecl Reverse::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  AVS_UNUSED(env);
  return new Reverse(args[0].AsClip());
}








/*****************************
 ******   Loop Filter   *******
 *****************************/

Loop::Loop(PClip _child, int times, int _start, int _end, IScriptEnvironment* env)
 : GenericVideoFilter(_child), start(_start), end(_end)
{
  start = clamp(start,0,vi.num_frames-1);
  end = clamp(end,start,vi.num_frames-1);
  frames = end-start+1;

  // Audio follows the video: pass k starts at the sample of output frame start + k * frames, so with a
  // fractional sample count per frame (48000 Hz at 30000/1001 fps) the passes are not all the same length
  // and the audio stays within one sample of the video. Without video the whole clip is looped.
  const int64_t child_samples = vi.num_audio_samples;
  aud_by_frames = vi.HasVideo();
  if (aud_by_frames) {
    aud_start = vi.AudioSamplesFromFrames(start);
    aud_span = vi.AudioSamplesFromFrames(start + frames) - aud_start;
  }
  else {
    aud_start = 0;
    aud_span = child_samples;
  }
  aud_out_end = aud_start;

  if (times<0) { // Loop nearly forever
    vi.num_frames = 10000000;
    end = vi.num_frames - 1;
    if (vi.HasAudio()) {
      // without video: start and end frame numbers are meaningless, 400000 seconds
      aud_out_end = aud_by_frames ? vi.AudioSamplesFromFrames(vi.num_frames) : Int32x32To64(400000, vi.audio_samples_per_second);
      vi.num_audio_samples = aud_out_end;
    }
  }
  else {
    vi.num_frames += (times-1) * frames;

    if (vi.num_frames < 0)
      env->ThrowError("Loop: Maximum number of frames exceeded.");

    end = start + times * frames - 1;
    if (vi.HasAudio()) {
      aud_out_end = aud_by_frames ? vi.AudioSamplesFromFrames(end + 1) : aud_span * times;
      // the rest of the clip after the loop follows its last pass
      vi.num_audio_samples = std::max<int64_t>(0, child_samples - (aud_start + aud_span) + aud_out_end);
    }
  }
}


// output sample where loop pass k starts
int64_t Loop::PassStart(int64_t k) const
{
  if (aud_by_frames)
    return vi.AudioSamplesFromFrames((int)(start + k * frames));
  return aud_start + k * aud_span;
}


PVideoFrame Loop::GetFrame(int n, IScriptEnvironment* env)
{
  return child->GetFrame(convert(n), env);
}


bool Loop::GetParity(int n)
{
  return child->GetParity(convert(n));
}

void Loop::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {
  const int bpas = vi.BytesPerAudioSample();
  char* samples = (char*)buf;

  // Each piece is mapped on its own: the result does not depend on how the request is split.
  while (count > 0) {
    int64_t get_start, get_count;
    if (aud_span <= 0) {               // nothing to loop
      get_start = start;
      get_count = count;
    }
    else if (start < aud_start) {      // head of clip
      get_start = start;
      get_count = aud_start - start;
    }
    else if (start >= aud_out_end) {   // tail of clip, after the last pass
      get_start = aud_start + aud_span + (start - aud_out_end);
      get_count = count;
    }
    else {                             // loop part: find the pass
      int64_t k;
      if (aud_by_frames)
        k = std::max<int64_t>(0, (int64_t)(vi.FramesFromAudioSamples(start) - this->start) / frames);
      else
        k = (start - aud_start) / aud_span;
      while (k > 0 && PassStart(k) > start) --k;
      while (PassStart(k + 1) <= start) ++k;
      const int64_t pass_start = PassStart(k);
      const int64_t pass_end = std::min(PassStart(k + 1), aud_out_end);
      get_start = aud_start + (start - pass_start);
      get_count = pass_end - start;
    }
    if (get_count > count) get_count = count;

    child->GetAudio(samples, get_start, get_count, env);

    samples += get_count * bpas;  // update dest start pointer
    start   += get_count;
    count   -= get_count;
  }
}

__inline int Loop::convert(int n)
{
  if (n>end) return n - end + start + frames - 1;
  else if (n>=start) return ((n - start) % frames) + start;
  else return n;
}


AVSValue __cdecl Loop::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  if (!args[0].AsClip()->GetVideoInfo().HasVideo() &&
       (args[2].Defined() || args[3].Defined())) {
    env->ThrowError("Loop: cannot use start or end frame numbers without a video track");
  }
  return new Loop(args[0].AsClip(), args[1].AsInt(-1), args[2].AsInt(0), args[3].AsInt(10000000),env);
}







/******************************
 ** Assorted factory methods **
 *****************************/


PClip __cdecl ColorClip(PClip a, int duration, AVSValue color, AVSValue color_yuv, AVSValue colors, float fps, IScriptEnvironment* env) {
  if (a->GetVideoInfo().HasVideo())
  {
    AVSValue blackness_args[] = { a, duration, color, color_yuv, colors };
    static const char* const arg_names[5] = { 0, 0, "color", "color_yuv", "colors" };
    return env->Invoke("BlankClip", AVSValue(blackness_args, 5), arg_names).AsClip();
  }
  else
  {
    AVSValue blackness_args[] = { a, duration, color, fps, color_yuv, colors };
    static const char* const arg_names[6] = { 0, 0, "color", "fps", "color_yuv", "colors" };
    return env->Invoke("BlankClip", AVSValue(blackness_args, 6), arg_names).AsClip();
  }
}

AVSValue __cdecl Create_Fade(AVSValue args, void* user_data, IScriptEnvironment* env) {
  check_float_params(args, "Fade", { { 3, "fps" }, { 5, "colors" } }, env);
  const int fade_type = (int)(intptr_t)user_data;

  const int duration = args[1].AsInt();
  const float fps = args[3].AsFloatf(24.0f);

  int offset = 0;

  PClip a = args[0].AsClip();

  switch (fade_type) {
  case FADE_MODE_OUT0:
  case FADE_MODE_IN0:
  case FADE_MODE_IO0: offset = 0; break;
  case FADE_MODE_OUT:
  case FADE_MODE_IN:
  case FADE_MODE_IO: offset = 1; break;
  case FADE_MODE_OUT2:
  case FADE_MODE_IN2:
  case FADE_MODE_IO2: offset = 2; break;
  }

  PClip b = ColorClip(a, duration + offset, args[2] /* color */, args[4] /* color_yuv */, args[5] /* colors */, fps, env);

  // 16 bit float: the color clip in 32 bit float as well (BlankClip on a 32 bit float template of a, no frames of a
  // are converted), blended in the fade (the color rounded to 16 bit float would be blended otherwise)
  PClip b32;
  if (a->GetVideoInfo().IsFloat16()) {
    AVSValue cb_args[] = { a, 32 };
    b32 = ColorClip(env->Invoke("ConvertBits", AVSValue(cb_args, 2)).AsClip(), duration + offset, args[2], args[4], args[5], fps, env);
  }

  if (fade_type == FADE_MODE_OUT0 || fade_type == FADE_MODE_OUT || fade_type == FADE_MODE_OUT2) {
    Dissolve* d = new Dissolve(a, b, duration, fps, env);
    d->SetFloatTwins(nullptr, b32);
    return d;
  }
  else if (fade_type == FADE_MODE_IN0 || fade_type == FADE_MODE_IN || fade_type == FADE_MODE_IN2) {
    Dissolve* d = new Dissolve(b, a, duration, fps, env);
    d->SetFloatTwins(b32, nullptr);
    return d;
  }
  else {
    /* IO In-Out: Dissolve(b, a, b), the clips pairwise as Dissolve::Create */
    Dissolve* d1 = new Dissolve(b, a, duration, fps, env);
    d1->SetFloatTwins(b32, nullptr);
    Dissolve* d2 = new Dissolve(d1, b, duration, fps, env);
    d2->SetFloatTwins(nullptr, b32);
    return d2;
  }
}
