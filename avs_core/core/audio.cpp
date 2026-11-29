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

#include <avisynth.h>

#ifdef AVS_WINDOWS
    #include <avs/win.h>
#else
    #include <avs/posix.h>
#endif

#include <avs/minmax.h>
#include "internal.h"

#include "audio.h"
#include "../convert/convert_audio.h"
#include <cstdio>
#include <cstdlib>
#include <new>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#define BIGBUFFSIZE (2048*1024) // Use a 2Mb buffer for EnsureVBRMP3Sync seeking & Normalize scanning

#ifndef INT16_MAX
#define INT16_MAX 32767
#endif
#ifndef INT16_MIN
#define INT16_MIN  (-32768)
#endif
#ifndef INT32_MAX
#define INT32_MAX 2147483647
#endif
#ifndef INT32_MIN
#define INT32_MIN  (-2147483647 - 1)
#endif
#ifndef INT64_MAX
#define INT64_MAX 9223372036854775807LL
#endif
#ifndef INT64_MIN
#define INT64_MIN  (-9223372036854775807LL - 1)
#endif

static int64_t signed_saturated_add64(int64_t x, int64_t y) {
  // determine the lower or upper bound of the result
  int64_t ret = (x < 0) ? INT64_MIN : INT64_MAX;
  // this is always well defined:
  // if x < 0 this adds a positive value to INT64_MIN
  // if x > 0 this subtracts a positive value from INT64_MAX
  int64_t comp = ret - x;
  // the condition is equivalent to this longer one.
#ifdef MSVC_PURE
  // Due to a compiler bug (bad code gen) in VS2022 MSVC 17.12.3 and before,
  // the short version of the condition cannot be used safely.
  // Issue is reported: https://developercommunity.visualstudio.com/t/Bad-code-gen-with-inlined-functions-with/10813706
  // Workaround is presented here, until the fix.
  // They seem to have it fixed in 17.13.1. Anyway, we keep this code path separated.
  if ((x < 0 && y > comp) || (x >= 0 && y <= comp))
#else
  if ((x < 0) == (y > comp)) // short, quicker one
#endif
    ret = x + y;
  return ret;
}

// ----------- Channels
// ffmpeg extras are not handled, only the first 18 bits
// which is defined in WAVEFORMATEXTENSIBLE and Avisynth.h AvsChannelMask

struct channel_name_t {
  const char* name;
  const char* description;
};

static const struct channel_name_t channel_names[] = {
    { "FL",  "front left"            },
    { "FR",  "front right"           },
    { "FC",  "front center"          },
    { "LFE", "low frequency"         },
    { "BL",  "back left"             },
    { "BR",  "back right"            },
    { "FLC", "front left-of-center"  },
    { "FRC", "front right-of-center" },
    { "BC",  "back center"           },
    { "SL",  "side left"             },
    { "SR",  "side right"            },
    { "TC",  "top center"            },
    { "TFL", "top front left"        },
    { "TFC", "top front center"      },
    { "TFR", "top front right"       },
    { "TBL", "top back left"         },
    { "TBC", "top back center"       },
    { "TBR", "top back right"        }
};

constexpr auto channel_names_size = sizeof(channel_names) / sizeof(channel_name_t);

struct channel_layout_name {
  const char* name;
  ChannelLayoutDescriptor_t layout;
};

static const struct channel_layout_name channel_layout_map[] = {
    { "mono",           AVS_CHANNEL_LAYOUT_MASK_MONO                },
    { "stereo",         AVS_CHANNEL_LAYOUT_MASK_STEREO              },
    { "2.1",            AVS_CHANNEL_LAYOUT_MASK_2POINT1             },
    { "3.0",            AVS_CHANNEL_LAYOUT_MASK_SURROUND            },
    { "3.0(back)",      AVS_CHANNEL_LAYOUT_MASK_2_1                 },
    { "4.0",            AVS_CHANNEL_LAYOUT_MASK_4POINT0             },
    { "quad",           AVS_CHANNEL_LAYOUT_MASK_QUAD                },
    { "quad(side)",     AVS_CHANNEL_LAYOUT_MASK_2_2                 },
    { "3.1",            AVS_CHANNEL_LAYOUT_MASK_3POINT1             },
    { "5.0",            AVS_CHANNEL_LAYOUT_MASK_5POINT0_BACK        },
    { "5.0(side)",      AVS_CHANNEL_LAYOUT_MASK_5POINT0             },
    { "4.1",            AVS_CHANNEL_LAYOUT_MASK_4POINT1             },
    { "5.1",            AVS_CHANNEL_LAYOUT_MASK_5POINT1_BACK        },
    { "5.1(side)",      AVS_CHANNEL_LAYOUT_MASK_5POINT1             },
    { "6.0",            AVS_CHANNEL_LAYOUT_MASK_6POINT0             },
    { "6.0(front)",     AVS_CHANNEL_LAYOUT_MASK_6POINT0_FRONT       },
    { "hexagonal",      AVS_CHANNEL_LAYOUT_MASK_HEXAGONAL           },
    { "6.1",            AVS_CHANNEL_LAYOUT_MASK_6POINT1             },
    { "6.1(back)",      AVS_CHANNEL_LAYOUT_MASK_6POINT1_BACK        },
    { "6.1(front)",     AVS_CHANNEL_LAYOUT_MASK_6POINT1_FRONT       },
    { "7.0",            AVS_CHANNEL_LAYOUT_MASK_7POINT0             },
    { "7.0(front)",     AVS_CHANNEL_LAYOUT_MASK_7POINT0_FRONT       },
    { "7.1",            AVS_CHANNEL_LAYOUT_MASK_7POINT1             },
    { "7.1(wide)",      AVS_CHANNEL_LAYOUT_MASK_7POINT1_WIDE_BACK   },
    { "7.1(wide-side)", AVS_CHANNEL_LAYOUT_MASK_7POINT1_WIDE        },
    { "7.1(top)",       AVS_CHANNEL_LAYOUT_MASK_7POINT1_TOP_BACK    },
    { "octagonal",      AVS_CHANNEL_LAYOUT_MASK_OCTAGONAL           },
    { "cube",           AVS_CHANNEL_LAYOUT_MASK_CUBE                },
    //{ "hexadecagonal",  AV_CHANNEL_LAYOUT_HEXADECAGONAL       }
    //{ "downmix",        AV_CHANNEL_LAYOUT_STEREO_DOWNMIX,     },
    //{ "22.2",           AV_CHANNEL_LAYOUT_22POINT2,           },
};

constexpr auto channel_layout_map_size = sizeof(channel_layout_map) / sizeof(channel_layout_name);

static unsigned int av_get_default_channel_layout(int nb_channels) {
  for (int i = 0; i < channel_layout_map_size; i++)
    if (nb_channels == channel_layout_map[i].layout.nb_channels)
      return channel_layout_map[i].layout.mask;
  return 0;
}

// similar to old ffmpeg method
static unsigned int get_channel_layout_single(const char* name, size_t name_len)
{
  // combined layout name
  for (int i = 0; i < channel_layout_map_size; i++) {
    if (strlen(channel_layout_map[i].name) == name_len &&
      !memcmp(channel_layout_map[i].name, name, name_len))
      return channel_layout_map[i].layout.mask;
  }
  // individual channel name
  for (int i = 0; i < channel_names_size; i++)
    if (channel_names[i].name &&
      strlen(channel_names[i].name) == name_len &&
      !memcmp(channel_names[i].name, name, name_len))
      return (unsigned int)1 << i;

  //get default by number of channels, syntax: number ending with 'c'
  char* end;
  errno = 0;
  long i = std::strtol(name, &end, 10);

  if (!errno && (end + 1 - name == name_len && *end == 'c'))
    return av_get_default_channel_layout(i);

  // return the directly given mask
  errno = 0;
  long long layout = std::strtoll(name, &end, 0);
  if (!errno && end - name == name_len) {
    if (layout > std::numeric_limits<unsigned int>::max())
      return 0;
    return (unsigned int)std::max(layout, 0LL);
  }
  return 0;
}

// returns layout mask from the layout name or channel name
// or from their combinations
unsigned int av_get_channel_layout(const char* name)
{
  const char* n, * e;
  const char* name_end = name + strlen(name);
  unsigned int layout = 0, layout_single;

  if(!_stricmp(name, "speaker_all"))
    return AvsChannelMask::MASK_SPEAKER_ALL;

  for (n = name; n < name_end; n = e + 1) {
    for (e = n; e < name_end && *e != '+' && *e != '|'; e++);
    layout_single = get_channel_layout_single(n, e - n);
    if (!layout_single)
      return 0;
    layout |= layout_single;
  }
  return layout;
}

unsigned int GetDefaultChannelLayout(int nChannels) {
  if (nChannels < 1 || nChannels > 8)
    return 0;
  return av_get_default_channel_layout(nChannels);

  /* old one:
  // Called from VfW export as well
  // 3.7.3 changes some defaults to match ffmpeg
  // 3 channels: Surround to 2.1
  // 4 channels: Quad to 4.0
  // 6 channels: 6.1(back) to 6.1
  const int SpeakerMasks[9] =
  { 0,
    //           chnls name      layout                             ffmpeg
    0x00004,     // 1  mono      -- -- FC                           AV_CH_LAYOUT_MONO              (AV_CH_FRONT_CENTER)
    0x00003,     // 2  stereo    FL FR                              AV_CH_LAYOUT_STEREO            (AV_CH_FRONT_LEFT|AV_CH_FRONT_RIGHT)
    0x0000B,     // 3  2.1       FL FR    LFE                       AV_CH_LAYOUT_2POINT1           (AV_CH_LAYOUT_STEREO|AV_CH_LOW_FREQUENCY)
    // 0x00007,  // 3  3.0       FL FR FC                           AV_CH_LAYOUT_SURROUND          (AV_CH_LAYOUT_STEREO|AV_CH_FRONT_CENTER)
    0x00107,     // 4  4.0       FL FR FC --  -- -- -- -- BC        AV_CH_LAYOUT_4POINT0           (AV_CH_LAYOUT_SURROUND|AV_CH_BACK_CENTER)
    // 0x00033,  // 4  quad      FL FR -- --  BL BR                 AV_CH_LAYOUT_QUAD              (AV_CH_LAYOUT_STEREO|AV_CH_BACK_LEFT|AV_CH_BACK_RIGHT)
    0x00037,     // 5  5.0       FL FR FC --  BL BR                 AV_CH_LAYOUT_5POINT0_BACK      (AV_CH_LAYOUT_SURROUND|AV_CH_BACK_LEFT|AV_CH_BACK_RIGHT)
    0x0003F,     // 6  5.1       FL FR FC LFE BL BR                 AV_CH_LAYOUT_5POINT1_BACK      (AV_CH_LAYOUT_5POINT0_BACK|AV_CH_LOW_FREQUENCY)
    0x0070F,     // 7  6.1       FL FR FC LFE -- -- -- -- BC SL SR  AV_CH_LAYOUT_6POINT1           (AV_CH_LAYOUT_5POINT1|AV_CH_BACK_CENTER)
    // 0x0013F,  // 7  6.1(back) FL FR FC LFE BL BR -- -- BC        AV_CH_LAYOUT_6POINT1_BACK      (AV_CH_LAYOUT_5POINT1_BACK|AV_CH_BACK_CENTER)
    0x0063F,     // 8  7.1       FL FR FC LFE BL BR -- -- -- SL SR  AV_CH_LAYOUT_7POINT1           (AV_CH_LAYOUT_5POINT1|AV_CH_BACK_LEFT|AV_CH_BACK_RIGHT)
  };
  return SpeakerMasks[nChannels];
  */
}

// popcount
static int channelcount_from_mask(unsigned int mask)
{
  unsigned long long y;
  y = mask * 0x0002000400080010ULL;
  y = y & 0x1111111111111111ULL;
  y = y * 0x1111111111111111ULL;
  y = y >> 60;
  return (int)y;
}

// gets the 'idx'th bit=1 from layout_mask and returns its bit index 
// or -1 if not found
// index can be used to channel_names
enum AVSChannel av_channel_layout_channel_from_index(const unsigned int channel_layout_mask,
    unsigned int idx)
{
  const int nb_channels = channelcount_from_mask(channel_layout_mask);
  if ((int)idx >= nb_channels)
    return AVSChannel::AVS_CHAN_IDX_NONE;

  for (int i = 0; i < 32; i++) { // unsigned int 32 bits
    if ((1ULL << i) & channel_layout_mask && !idx--)
      return (enum AVSChannel)i;
  }

  return AVSChannel::AVS_CHAN_IDX_NONE;
}

std::string channel_layout_to_str(const unsigned int channel_layout_mask)
{
  // special
  if (channel_layout_mask == AvsChannelMask::MASK_SPEAKER_ALL)
    return "speaker_all";

  // find direct match
  for (int i = 0; i < channel_layout_map_size; i++) {
    if (channel_layout_mask == channel_layout_map[i].layout.mask) {
      return channel_layout_map[i].name;
    }
  }

  // return channel combo:
  // e.g. "2 channels (FC+LFE)"

  const int nb_channels = channelcount_from_mask(channel_layout_mask);

  std::string bp;

  if (nb_channels)
    bp = std::to_string(nb_channels) + " channels (";
  for (int i = 0; i < nb_channels; i++) {
    enum AVSChannel ch = av_channel_layout_channel_from_index(channel_layout_mask, i);

    if (i)
      bp += "+";

    if (ch == AVSChannel::AVS_CHAN_IDX_NONE)
      bp += "NONE";
    else if ((unsigned int)ch < channel_names_size)
      bp += channel_names[(unsigned int)ch].name;
  }
  if (nb_channels) {
    bp += ")";
    return bp;
  }
  bp = "(Error. Mask=" + std::to_string(channel_layout_mask) + ")";
  return bp;
}

/********************************************************************
***** Declare index of new filters for Avisynth's filter engine *****
********************************************************************/

static AVSValue __cdecl AudioStats_Create(AVSValue args, void*, IScriptEnvironment* env);

extern const AVSFunction Audio_filters[] = {
                                { "DelayAudio", BUILTIN_FUNC_PREFIX, "cf", DelayAudio::Create },
                                { "AmplifydB", BUILTIN_FUNC_PREFIX, "cf+", Amplify::Create_dB },
                                { "Amplify", BUILTIN_FUNC_PREFIX, "cf+", Amplify::Create },
                                { "AssumeSampleRate", BUILTIN_FUNC_PREFIX, "ci", AssumeRate::Create },
                                { "Normalize", BUILTIN_FUNC_PREFIX, "c[volume]f[show]b", Normalize::Create },
                                { "AudioStats", BUILTIN_FUNC_PREFIX, "c[threshold]f[per_channel]b", AudioStats_Create },
                                { "MixAudio", BUILTIN_FUNC_PREFIX, "cc[clip1_factor]f[clip2_factor]f", MixAudio::Create },
                                { "ResampleAudio", BUILTIN_FUNC_PREFIX, "ci[]i", ResampleAudio::Create },
                                { "ConvertToMono", BUILTIN_FUNC_PREFIX, "c", ConvertToMono::Create },
                                { "EnsureVBRMP3Sync", BUILTIN_FUNC_PREFIX, "c", EnsureVBRMP3Sync::Create },
                                { "MergeChannels", BUILTIN_FUNC_PREFIX, "c+", MergeChannels::Create },
                                { "MonoToStereo", BUILTIN_FUNC_PREFIX, "cc", MergeChannels::Create },
                                { "GetLeftChannel", BUILTIN_FUNC_PREFIX, "c", GetChannel::Create_left },
                                { "GetRightChannel", BUILTIN_FUNC_PREFIX, "c", GetChannel::Create_right },
                                { "GetChannel", BUILTIN_FUNC_PREFIX, "ci+", GetChannel::Create_n },
                                { "GetChannels", BUILTIN_FUNC_PREFIX, "ci+", GetChannel::Create_n },     // Alias to ease use!
                                { "KillVideo", BUILTIN_FUNC_PREFIX, "c", KillVideo::Create },
                                { "KillAudio", BUILTIN_FUNC_PREFIX, "c", KillAudio::Create },
                                { "ConvertAudioTo16bit", BUILTIN_FUNC_PREFIX, "c", ConvertAudio::Create_16bit },   // in convertaudio.cpp
                                { "ConvertAudioTo8bit", BUILTIN_FUNC_PREFIX, "c", ConvertAudio::Create_8bit },
                                { "ConvertAudioTo24bit", BUILTIN_FUNC_PREFIX, "c", ConvertAudio::Create_24bit },
                                { "ConvertAudioTo32bit", BUILTIN_FUNC_PREFIX, "c", ConvertAudio::Create_32bit },
                                { "ConvertAudioToFloat", BUILTIN_FUNC_PREFIX, "c", ConvertAudio::Create_float },
                                { "ConvertAudio", BUILTIN_FUNC_PREFIX, "cii", ConvertAudio::Create_Any }, // For plugins to Invoke()
                                { "SetChannelMask", BUILTIN_FUNC_PREFIX, "cbi", SetChannelMask::Create },
                                { "SetChannelMask", BUILTIN_FUNC_PREFIX, "cs", SetChannelMask::Create },
                                { 0 }
                              };

// Note - floats should not be clipped - they will be clipped, when they are converted back to ints.
// Vdub can handle 8/16 bit, and reads 32bit, but cannot play/convert it. Floats doesn't make sense
// in AVI. So for now convert back to 16 bit always.

// Always! FIXME: Most int64's are often cropped to ints - count is ok to be int, but not start

// For plugins to env->Invoke()

AVSValue __cdecl ConvertAudio::Create_Any(AVSValue args, void*, IScriptEnvironment*) {
  return Create(args[0].AsClip(), args[1].AsInt(), args[2].AsInt());
}

// For explicit conversions

AVSValue __cdecl ConvertAudio::Create_16bit(AVSValue args, void*, IScriptEnvironment*) {
  return Create(args[0].AsClip(), SAMPLE_INT16, SAMPLE_INT16);
}

AVSValue __cdecl ConvertAudio::Create_8bit(AVSValue args, void*, IScriptEnvironment*) {
  return Create(args[0].AsClip(), SAMPLE_INT8, SAMPLE_INT8);
}


AVSValue __cdecl ConvertAudio::Create_32bit(AVSValue args, void*, IScriptEnvironment*) {
  return Create(args[0].AsClip(), SAMPLE_INT32, SAMPLE_INT32);
}

AVSValue __cdecl ConvertAudio::Create_float(AVSValue args, void*, IScriptEnvironment*) {
  return Create(args[0].AsClip(), SAMPLE_FLOAT, SAMPLE_FLOAT);
}

AVSValue __cdecl ConvertAudio::Create_24bit(AVSValue args, void*, IScriptEnvironment*) {
  return Create(args[0].AsClip(), SAMPLE_INT24, SAMPLE_INT24);
}


#if defined(X86_32) && defined(MSVC) && !defined(__clang__)
void FilterUD_mmx(short *Xp, unsigned Ph, int _inc, int _dhb, short *p_Imp, unsigned End);
#endif


/*************************************
 *******   Assume SampleRate  ********
 *************************************/

AssumeRate::AssumeRate(PClip _clip, int _rate)
    : NonCachedGenericVideoFilter(_clip) {
  if (_rate < 0)
    _rate = 0;
  if (vi.SamplesPerSecond() == 0)  // Don't add audio if none is present.
    _rate = 0;

  vi.audio_samples_per_second = _rate;
}

AVSValue __cdecl AssumeRate::Create(AVSValue args, void*, IScriptEnvironment*) {
  return new AssumeRate(args[0].AsClip(), args[1].AsInt());
}





/******************************************
 *******   Convert Audio -> Mono     ******
 *******   Supports int16 & float    ******
 *****************************************/

ConvertToMono::ConvertToMono(PClip _clip) :
  GenericVideoFilter(ConvertAudio::Create(_clip, SAMPLE_INT16 | SAMPLE_FLOAT, SAMPLE_FLOAT)),
  tempbuffer(NULL)
{
  channels = vi.AudioChannels();
  vi.nchannels = 1;
  vi.SetChannelMask(true, AvsChannelMask::MASK_SPEAKER_FRONT_CENTER);
  tempbuffer_size = 0;
}


void __stdcall ConvertToMono::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {
  std::lock_guard<std::mutex> lock(audio_mutex); // per instance audio state; video passes unlocked
  if (tempbuffer_size) {
    if (tempbuffer_size < count) {
      delete[] tempbuffer;
      tempbuffer = new char[(unsigned)(count * channels * vi.BytesPerChannelSample())];
      tempbuffer_size = (int)count;
    }
  } else {
    tempbuffer = new char[(unsigned)(count * channels * vi.BytesPerChannelSample())];
    tempbuffer_size = (int)count;
  }

  child->GetAudio(tempbuffer, start, count, env);

  if (vi.IsSampleType(SAMPLE_INT16)) {
    signed short* samples = (signed short*)buf;
    signed short* tempsamples = (signed short*)tempbuffer;
    const int rchannels = 65536 / channels;

    for (int i = 0; i < (int)count; i++) { // Defeat slow default "(int64_t)i < count"
      int tsample = 0;
      for (int j = 0 ; j < channels; j++)
        tsample += *tempsamples++; // Accumulate samples
      samples[i] = (signed short)((tsample * rchannels + 32768) >> 16); // tsample * (1/channels) + 0.5
    }
  }
  else if (vi.IsSampleType(SAMPLE_FLOAT)) {
    SFLOAT* samples = (SFLOAT*)buf;
    SFLOAT* tempsamples = (SFLOAT*)tempbuffer;
    const SFLOAT f_rchannels = SFLOAT(1.0 / channels);

    for (int i = 0; i < (int)count; i++) { // Defeat slow default "(int64_t)i < count"
      SFLOAT tsample = 0.0f;
      for (int j = 0 ; j < channels; j++)
        tsample += *tempsamples++; // Accumulate samples
      samples[i] = (tsample * f_rchannels);
    }
  }
}

int __stdcall ConvertToMono::SetCacheHints(int cachehints, int frame_range) {
  AVS_UNUSED(frame_range);

  switch (cachehints) {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  default:
    break;
  }
  return 0;
}

PClip ConvertToMono::Create(PClip clip) {
  if (!clip->GetVideoInfo().HasAudio())
    return clip;
  if (clip->GetVideoInfo().AudioChannels() == 1)
    return clip;
  else
    return new ConvertToMono(clip);
}

AVSValue __cdecl ConvertToMono::Create(AVSValue args, void*, IScriptEnvironment*) {
  return Create(args[0].AsClip());
}

/******************************************
 *******   Ensure VBR mp3 sync,      ******
 *******    by always reading audio  ******
 *******    sequencial.              ******
 *****************************************/

// EnsureVBRMP3Sync adds a 1MB audio cache and causes a high penalty for any out of order
// accesses outside the audio cache: a seek to zero plus a linear read up to the new position.

EnsureVBRMP3Sync::EnsureVBRMP3Sync(PClip _clip)
    : GenericVideoFilter(_clip) {
  last_end = 0;
}


void __stdcall EnsureVBRMP3Sync::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {
  std::lock_guard<std::mutex> lock(audio_mutex); // per instance audio state; video passes unlocked

  if (start != last_end) { // Reread!
    int64_t bcount = count;
    int64_t offset = 0;
    char* samples = (char*)buf;
    bool bigbuff=false;

    if (start > last_end)
      offset = last_end; // Skip forward only if the skipped to position is in front of last position.

  if ((count < start-offset) && (vi.BytesFromAudioSamples(count) < BIGBUFFSIZE)) {
    samples = new(std::nothrow) char[BIGBUFFSIZE];
    if (samples) {
      bigbuff=true;
      bcount = vi.AudioSamplesFromBytes(BIGBUFFSIZE);
    }
    else {
      samples = (char*)buf; // malloc failed just reuse clients buffer
    }
  }
    while (offset + bcount < start) { // Read whole blocks of 'bcount' samples
      child->GetAudio(samples, offset, bcount, env);
      offset += bcount;
    } // Read until 'start'
    child->GetAudio(samples, offset, start - offset, env);  // Now we're at 'start'
    offset += start - offset;
    if (bigbuff) delete[] samples;
    if (offset != start)
      env->ThrowError("EnsureVBRMP3Sync [Internal error]: Offset should be %i, but is %i", start, offset);
  }
  child->GetAudio(buf, start, count, env);
  last_end = start + count;
}


int __stdcall EnsureVBRMP3Sync::SetCacheHints(int cachehints, int frame_range) {
  AVS_UNUSED(frame_range);
  // Enable CACHE_AUDIO on parent cache and juice it up to 1Mb

  switch (cachehints) {
    case CACHE_GET_MTMODE:
      return MT_NICE_FILTER;

    case CACHE_GETCHILD_AUDIO_MODE: // Parent Cache asking Child for desired audio cache mode
      return CACHE_AUDIO;

    case CACHE_GETCHILD_AUDIO_SIZE: // Parent Cache asking Child for desired audio cache size
      return 1024*1024;

    default:
      break;
  }
  return 0;
}

AVSValue __cdecl EnsureVBRMP3Sync::Create(AVSValue args, void*, IScriptEnvironment*) {
  return new EnsureVBRMP3Sync(args[0].AsClip());
}


/*******************************************
 *******   Mux 'N' sources, so the      ****
 *******   total channels is the sum of ****
 *******   the channels in the 'N' clip ****
 *******************************************/

MergeChannels::MergeChannels(PClip _clip, int _num_children, PClip* _child_array, IScriptEnvironment* env) :
  GenericVideoFilter(_clip), tempbuffer(NULL), child_array(_child_array), num_children(_num_children)
{
  clip_channels = new int[num_children];
  clip_offset = new signed char * [num_children];
  clip_channels[0] = vi.AudioChannels();

  for (int i = 1;i < num_children;i++) {
    PClip tclip = child_array[i];
    child_array[i] = ConvertAudio::Create(tclip, vi.SampleType(), vi.SampleType());  // Clip 2 should now be same type as clip 1.
    const VideoInfo& vi2 = child_array[i]->GetVideoInfo();

    if (vi.audio_samples_per_second != vi2.audio_samples_per_second) {
      env->ThrowError("MergeChannels: Clips must have same sample rate! Use ResampleAudio()!");  // Could be removed for fun :)
    }
    if (vi.SampleType() != vi2.SampleType())
      env->ThrowError("MergeChannels: Clips must have same sample type! Use ConvertAudio()!");    // Should never happend!
    clip_channels[i] = vi2.AudioChannels();
    vi.nchannels += vi2.AudioChannels();
  }

  if (vi.AudioChannels() <= 8)
    vi.SetChannelMask(true, GetDefaultChannelLayout(vi.AudioChannels()));
  else
    vi.SetChannelMask(false, 0); // over 8: no guess

  tempbuffer_size = 0;
}

MergeChannels::~MergeChannels() {
  if (tempbuffer_size) {
    delete[] tempbuffer;
    tempbuffer_size=0;
  }
  delete[] clip_channels;
  delete[] clip_offset;
  delete[] child_array;
}


void __stdcall MergeChannels::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {
  std::lock_guard<std::mutex> lock(audio_mutex); // per instance audio state; video passes unlocked
  if (tempbuffer_size < count) {
    if (tempbuffer_size) delete[] tempbuffer;
    tempbuffer = new signed char[(unsigned)(count * vi.BytesPerAudioSample())];
    tempbuffer_size = (int)count;
  }
  // Get audio:
  const int channel_offset = (int)count * vi.BytesPerChannelSample();  // Offset per channel
  int i, c_channel = 0;

  for (i = 0;i < num_children;i++) {
    child_array[i]->GetAudio(tempbuffer + (c_channel*channel_offset), start, count, env);
    clip_offset[i] = tempbuffer + (c_channel * channel_offset);
    c_channel += clip_channels[i];
  }

  // Interleave channels
  char* samples = (char*) buf;
  const int bpcs = vi.BytesPerChannelSample();
  const int bps = vi.BytesPerAudioSample();
  int dst_offset = 0;
  for (i = 0;i < num_children;i++) {
    signed char* src_buf = clip_offset[i];
  const int bpcc = bpcs*clip_channels[i];

  switch (bpcc) {

  case 2: { // mono 16 bit
        for (int l = 0, k=dst_offset; l < count; l++, k+=bps) {
          *(short*)(samples+k) = ((short*)src_buf)[l];
        }
        break;
      }
  case 4: { // mono float/32 bit, stereo 16 bit
        for (int l = 0, k=dst_offset; l < count; l++, k+=bps) {
          *(int*)(samples+k) = ((int*)src_buf)[l];
        }
        break;
      }
  case 8: { // stereo float/32 bit
#ifdef INTEL_INTRINSICS
#if defined(X86_32) && defined(MSVC)
    if (env->GetCPUFlags() & CPUF_MMX)
    {
      __asm
      {
        mov eax,[src_buf]
        mov edi,[samples]
        mov ecx,dword ptr[count]
        add edi,[dst_offset]
        test ecx,ecx
        mov edx,[bps]    ; bytes per strip
        jz done
        shr ecx,1        ; CF=count&1, count>>=1
        jnc label        ; count was even

        movq mm1,[eax]    ; do 1 odd quad
        add eax,8
        movq [edi],mm1
        add edi,edx
        test ecx,ecx
        jz done
        align 16
      label:
        movq mm0,[eax]    ; do pairs of quads
        movq mm1,[eax+8]
        add eax,16
        movq [edi],mm0
        movq [edi+edx],mm1
        lea edi,[edi+edx*2]
        loop label
      done:
        emms
      }
    }
    else
#endif // X86_32
#endif
    {
      for (int l = 0, k=dst_offset; l < count; l++, k+=bps)
      {
        *(int64_t*)(samples+k) = ((int64_t*)src_buf)[l];
      }
    }
        break;
      }
  default: { // everything else, 1 byte at a time
        for (int l = 0; l < count; l++) {
          for (int k = 0; k < bpcc; k++) {
            samples[dst_offset + (l*bps) + k] = src_buf[(l*bpcc) + k];
          }
        }
      }
    }
    dst_offset += bpcc;
  }
}

int __stdcall MergeChannels::SetCacheHints(int cachehints, int frame_range) {
  AVS_UNUSED(frame_range);

  switch (cachehints) {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  default:
    break;
  }
  return 0;
}

AVSValue __cdecl MergeChannels::Create(AVSValue args, void*, IScriptEnvironment* env) {
  int num_args;
  PClip* child_array;

  if (args[0].IsArray()) {
    num_args = args[0].ArraySize();
    if (num_args == 1)
      return args[0][0];

    child_array = new PClip[num_args];
    for (int i = 0; i < num_args; ++i)
      child_array[i] = args[0][i].AsClip();

    return new MergeChannels(args[0][0].AsClip(), num_args, child_array, env);
  }
  // MonoToStereo Case
  num_args = 2;
  child_array = new PClip[num_args];
  child_array[0] = GetChannel::Create_left(args[0].AsClip());
  child_array[1] = GetChannel::Create_right(args[1].AsClip());

  return new MergeChannels(child_array[0], num_args, child_array, env);
}


/***************************************************
 *******   Get left or right                 *******
 *******    channel from a stereo source     *******
 ***************************************************/



GetChannel::GetChannel(PClip _clip, int* _channel, int _numchannels) :
  GenericVideoFilter(_clip), tempbuffer(NULL), channel(_channel), numchannels(_numchannels)
{
  cbps = vi.BytesPerChannelSample();
  src_bps = vi.BytesPerAudioSample();
  vi.nchannels = numchannels;
  tempbuffer_size = 0;
  dst_bps = vi.BytesPerAudioSample();

  if (vi.AudioChannels() <= 8)
    vi.SetChannelMask(true, GetDefaultChannelLayout(vi.AudioChannels()));
  else
    vi.SetChannelMask(false, 0); // over 8: no guess
}


void __stdcall GetChannel::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {
  std::lock_guard<std::mutex> lock(audio_mutex); // per instance audio state; video passes unlocked
  if (tempbuffer_size < count) {
    if (tempbuffer_size) delete[] tempbuffer;
    tempbuffer = new char[(unsigned)(count * src_bps)];
    tempbuffer_size = (int)count;
  }
  child->GetAudio(tempbuffer, start, count, env);

  switch (cbps) {
  case 1: {    // 8 bit
      char* samples = (char*)buf;
      char* tbuff = tempbuffer;
      for (int i = 0; i < count; i++) {
        for (int k = 0; k < numchannels; k++) {
          *(samples++) = tbuff[channel[k]];
        }
        tbuff += src_bps;
      }
    break;
    }
  case 2: {    // 16 bit
      short* samples = (short*)buf;
      short* tbuff = (short*)tempbuffer;
      for (int i = 0; i < count; i++) {
        for (int k = 0; k < numchannels; k++) {
          *(samples++) = tbuff[channel[k]];
        }
        tbuff += src_bps>>1;
      }
    break;
    }
  case 4: {    // float/32 bit
      int* samples = (int*)buf;
      int* tbuff = (int*)tempbuffer;
      for (int i = 0; i < count; i++) {
        for (int k = 0; k < numchannels; k++) {
          *(samples++) = tbuff[channel[k]];
        }
        tbuff += src_bps>>2;
      }
    break;
    }
  default: {  // 24 bit, etc
      char* samples = (char*)buf;
      char* tbuff = tempbuffer;
      for (int i = 0; i < count; i++) {
        for (int k = 0; k < numchannels; k++) {
          int src_o = channel[k] * cbps;
          for (int j = src_o; j < src_o+cbps; j++)
            *(samples++) = tbuff[j];
        }
        tbuff += src_bps;
      }
    break;
    }
  }
}

int __stdcall GetChannel::SetCacheHints(int cachehints, int frame_range) {
  AVS_UNUSED(frame_range);

  switch (cachehints) {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  default:
    break;
  }
  return 0;
}

PClip GetChannel::Create_left(PClip clip) {

  if (clip->GetVideoInfo().AudioChannels() != 1) {
    int* ch = new int[1];
    ch[0] = 0;
    clip = new GetChannel(clip, ch, 1);
  }
  // do not preserve 'left'ness
  return new SetChannelMask(clip, true, AvsChannelMask::MASK_SPEAKER_FRONT_CENTER);
}

PClip GetChannel::Create_right(PClip clip) {
  if (clip->GetVideoInfo().AudioChannels() != 1)
  {
    int* ch = new int[1];
    ch[0] = 1;
    clip = new GetChannel(clip, ch, 1);
  }
  // do not preserve 'right'ness
  return new SetChannelMask(clip, true, AvsChannelMask::MASK_SPEAKER_FRONT_CENTER);
}

PClip GetChannel::Create_n(PClip clip, int* n, int numchannels) {
  return new GetChannel(clip, n, numchannels);
}

AVSValue __cdecl GetChannel::Create_left(AVSValue args, void*, IScriptEnvironment*) {
  return Create_left(args[0].AsClip());
}

AVSValue __cdecl GetChannel::Create_right(AVSValue args, void*, IScriptEnvironment*) {
  return Create_right(args[0].AsClip());
}

AVSValue __cdecl GetChannel::Create_n(AVSValue args, void*, IScriptEnvironment* env) {
  AVSValue args_c = args[1];
  const int num_args = args_c.ArraySize();
  int* child_array = new int[num_args];
  for (int i = 0; i < num_args; ++i) {
    child_array[i] = args_c[i].AsInt() - 1;  // Beware: Channel is 0-based in code and 1 based in scripts
    if (child_array[i] >= args[0].AsClip()->GetVideoInfo().AudioChannels())
      env->ThrowError("GetChannel: Attempted to request a channel that didn't exist!");
    if (child_array[i] < 0)
      env->ThrowError("GetChannel: There are no channels below 1! (first channel is 1)");
  }
  return Create_n(args[0].AsClip(), child_array, num_args);
}

/******************************
 *******   Kill Video  ********
 ******************************/

KillVideo::KillVideo(PClip _clip)
    : GenericVideoFilter(_clip) {
  vi.width = 0;
  vi.height= 0;
  vi.fps_numerator  = 0;
  vi.fps_denominator= 0;
  vi.num_frames = 0;
  vi.pixel_type = 0;
  vi.image_type = 0;
}

AVSValue __cdecl KillVideo::Create(AVSValue args, void*, IScriptEnvironment*) {
  return new KillVideo(args[0].AsClip());
}


/******************************
 *******   Kill Audio  ********
 ******************************/

KillAudio::KillAudio(PClip _clip)
    : NonCachedGenericVideoFilter(_clip) {
  vi.audio_samples_per_second = 0;
  vi.sample_type = 0;
  vi.num_audio_samples = 0;
  vi.nchannels = 0;
  vi.SetChannelMask(false, 0);
}

AVSValue __cdecl KillAudio::Create(AVSValue args, void*, IScriptEnvironment*) {
  return new KillAudio(args[0].AsClip());
}

/******************************
 ****** Set Channel Mask ******
 ******************************/

SetChannelMask::SetChannelMask(PClip _clip, bool IsChannelMaskKnown, unsigned int dwChannelMask)
  : NonCachedGenericVideoFilter(_clip) {
  vi.SetChannelMask(IsChannelMaskKnown, dwChannelMask);
}

AVSValue __cdecl SetChannelMask::Create(AVSValue args, void*, IScriptEnvironment* env) {
  if (args[1].IsString()) {
    const char* channelName = args[1].AsString("");
    if (*channelName) {
      unsigned int channelMask = av_get_channel_layout(channelName);
      if (channelMask == 0)
        env->ThrowError("SetChannelMask: could not find channel descriptor/combo '%s'\n", channelName);
      return new SetChannelMask(args[0].AsClip(), true, channelMask);
    }
    // fallthrough, "" given -> unknown
  }
  else {
    const bool known = args[1].AsBool(false);
    if (known)
      return new SetChannelMask(args[0].AsClip(), true, args[2].AsInt(0));
  }
  return new SetChannelMask(args[0].AsClip(), false, 0);
}


/******************************
 *******   Delay Audio   ******
 *****************************/

DelayAudio::DelayAudio(double delay, PClip _child)
    : GenericVideoFilter(_child), delay_samples(int64_t(delay * vi.audio_samples_per_second + 0.5)) {
  vi.num_audio_samples += delay_samples;
}


void DelayAudio::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {
  child->GetAudio(buf, start - delay_samples, count, env);
}


AVSValue __cdecl DelayAudio::Create(AVSValue args, void*, IScriptEnvironment* env) {
  check_float_params(args, "DelayAudio", { { 1, "seconds" } }, env);
  return new DelayAudio(args[1].AsFloat(), args[0].AsClip());
}


/********************************
 *******   Amplify Audio   ******
 *******************************/


Amplify::Amplify(PClip _child, float* _volumes, int* _i_v)
    : GenericVideoFilter(ConvertAudio::Create(_child, SAMPLE_INT16 | SAMPLE_FLOAT | SAMPLE_INT32, SAMPLE_FLOAT)),
volumes(_volumes), i_v(_i_v) { }


Amplify::~Amplify()
{
    if (volumes) { delete[] (float*)volumes; volumes=0; }
    if (i_v)     { delete[] (int*)i_v;     i_v=0;     }
}


void __stdcall Amplify::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {
  child->GetAudio(buf, start, count, env);
  int channels = vi.AudioChannels();
  int countXchannels = (int)count*channels;

  if (vi.SampleType() == SAMPLE_INT16) {
#if defined(X86_32) && defined(MSVC)
    const short* endsample = (short*)buf + countXchannels;
    const int* iv = i_v;

    __asm {
          mov	 ecx, [iv]
          mov	 edi, [buf]
          align  16
iloop0:
          xor	 esi, esi					; j
jloop0:
          mov	 eax, DWORD PTR [ecx+esi*4]	; i_v[j]
          movsx	 edx, WORD PTR [edi]		; *samples
          inc	 esi						; j++
          imul	 edx
          add	 edi, 2						; samples++
          add	 eax, 65536
          adc	 edx, 0

          cmp	 edx, -1					; if (nh < -1) return MIN_SHORT;
          jge	 notnegsat0
          mov	 eax, -32768
          jmp	 saturate0
notnegsat0:
          test	 edx, edx					; if (nh >  0) return MAX_SHORT;
          jle	 notpossat0
          mov	 eax, 32767
          jmp	 saturate0
notpossat0:
          shrd	 eax, edx, 17				; n>>17
saturate0:
          mov	 WORD PTR [edi-2], ax		; *samples
          cmp	 esi, [channels]			; j < channels
          jl	 jloop0

          cmp	 edi, [endsample]
          jl	 iloop0
    }
#else
  short* samples = (short*)buf;
  for (int i = 0; i < countXchannels; i+=channels) {
    for (int j = 0; j < channels; j++) {
      samples[i + j] = (short)clamp(
        signed_saturated_add64(Int32x32To64(samples[i + j], i_v[j]), 65536) >> 17,
        (int64_t)INT16_MIN,
        (int64_t)INT16_MAX);
    }
  }
#endif // X86_32

    return ;
  }

  if (vi.SampleType() == SAMPLE_INT32) {
#if defined(X86_32) && defined(MSVC)
    const int* endsample = (int*)buf + countXchannels;
    const int* iv = i_v;

    __asm {
          mov	 ecx, [iv]
          mov	 edi, [buf]
          align  16
iloop1:
          xor	 esi, esi					; j
jloop1:
          mov	 eax, DWORD PTR [ecx+esi*4]	; i_v[j]
          mov  	 edx, DWORD PTR [edi]		; *samples
          inc	 esi						; j++
          imul	 edx
          add	 edi, 4						; samples++
          add	 eax, 65536
          adc	 edx, 0

          cmp	 edx,0xffff0000				; if (nh < -65536) return MIN_INT;
          jge	 notnegsat1
          mov	 eax, 0x80000000
          jmp	 saturate1
notnegsat1:
          cmp 	 edx,0x0000ffff				; if (nh >  65535) return MAX_INT;
          jle	 notpossat1
          mov	 eax, 0x7fffffff
          jmp	 saturate1
notpossat1:
          shrd	 eax, edx, 17				; n>>17
saturate1:
          mov	 DWORD PTR [edi-4], eax		; *samples
          cmp	 esi, [channels]			; j < channels
          jl	 jloop1

          cmp	 edi, [endsample]
          jl	 iloop1
    }
#else
  int* samples = (int*)buf;
  for (int i = 0; i < countXchannels; i+=channels) {
    for (int j = 0;j < channels;j++) {
      samples[i + j] = (int)clamp(
        signed_saturated_add64(Int32x32To64(samples[i + j], i_v[j]), 65536) >> 17,
        (int64_t)INT32_MIN,
        (int64_t)INT32_MAX);
    }
  }
#endif // X86_32

    return ;
  }
  if (vi.SampleType() == SAMPLE_FLOAT) {
    SFLOAT* samples = (SFLOAT*)buf;
    for (int i = 0; i < countXchannels; i+=channels) {
      for (int j = 0;j < channels;j++) {				// Does not saturate, as other filters do.
        samples[i + j] = samples[i + j] * volumes[j];	// We should saturate only on conversion.
      }
    }
    return ;
  }
}


AVSValue __cdecl Amplify::Create(AVSValue args, void*, IScriptEnvironment* env) {
  check_float_params(args, "Amplify", { { 1, "amount" } }, env);
  if (!args[0].AsClip()->GetVideoInfo().AudioChannels())
    return args[0];
  AVSValue args_c = args[1];
  const int num_args = args_c.ArraySize();
  const int ch = args[0].AsClip()->GetVideoInfo().AudioChannels();
  float* child_array = new float[ch];
  int* i_child_array = new int[ch];
  for (int i = 0; i < ch; ++i) {
    child_array[i] = args_c[min(i, num_args - 1)].AsFloatf();
    i_child_array[i] = int(child_array[i] * 131072.0f + 0.5f);

  }
  return new Amplify(args[0].AsClip(), child_array, i_child_array);
}



AVSValue __cdecl Amplify::Create_dB(AVSValue args, void*, IScriptEnvironment* env) {
  check_float_params(args, "AmplifydB", { { 1, "amount" } }, env);
  if (!args[0].AsClip()->GetVideoInfo().AudioChannels())
    return args[0];
  AVSValue args_c = args[1];
  const int num_args = args_c.ArraySize();
  const int ch = args[0].AsClip()->GetVideoInfo().AudioChannels();
  float* child_array = new float[ch];
  int* i_child_array = new int[ch];
  for (int i = 0; i < ch; ++i) {
    // in double, rounded to float once: 20*log10 based dB values (AudioStats) give back the exact factor
    child_array[i] = (float)std::pow(10.0, args_c[min(i, num_args - 1)].AsFloat() / 20.0);
    i_child_array[i] = int(child_array[i] * 131072.0f + 0.5f); // .17 int arithmetic

  }
  return new Amplify(args[0].AsClip(), child_array, i_child_array);
}


/*****************************
 ***** Audio scan: shared by Normalize and AudioStats
 ******************************/

namespace {

struct AudioChannelStats {
  double min = INFINITY;
  double max = -INFINITY;
  double sum = 0.0;
  double sumsq = 0.0;
  float peak = 0.0f;         // max |x|
  int64_t peak_sample = 0;   // first position of the peak, in samples per channel
  int64_t clipped = 0;       // samples at or beyond full scale
};

// |x| histogram on the float bit pattern: 8 mantissa bits per bin (about 0.03 dB), no log per sample
constexpr int AUDIO_HIST_SHIFT = 15;
constexpr int AUDIO_HIST_BINS = 1 << (31 - AUDIO_HIST_SHIFT); // sign bit cleared

struct AudioScanResult {
  int64_t samples = 0; // scanned samples per channel
  std::vector<AudioChannelStats> channels;
  std::vector<std::vector<uint64_t>> hist; // per channel, empty when not requested
};

// Reads the clip (SAMPLE_INT16 or SAMPLE_FLOAT) from the start, values normalized to full scale = 1.0.
// clip_level: positive full scale of the original sample type (an integer source cannot reach +1.0);
//   the negative full scale is -1.0 for all types.
// stop_peak: stop after the block in which a channel peak reaches it; 0 (or below) reads everything.
//   An explicit "off" value: an infinite sample must not end a full scan.
// Non-finite samples: +-inf counts in min, max, peak and clipped (sum, rms, mean become inf); NaN is skipped by
//   min, max and peak, but makes sum, rms and mean NaN.
static void scan_audio(const PClip& clip, float clip_level, bool histogram, float stop_peak,
  AudioScanResult& r, IScriptEnvironment* env)
{
  const VideoInfo& vi = clip->GetVideoInfo();
  const int nch = vi.AudioChannels();
  r.samples = 0;
  r.channels.assign(nch, AudioChannelStats());
  r.hist.clear();
  if (histogram)
    r.hist.assign(nch, std::vector<uint64_t>(AUDIO_HIST_BINS, 0));
  const int64_t total = vi.num_audio_samples;
  if (total <= 0 || nch <= 0)
    return;

  const bool is_int16 = vi.SampleType() == SAMPLE_INT16;
  const int64_t block = std::max<int64_t>(1, vi.AudioSamplesFromBytes(BIGBUFFSIZE));
  std::vector<float> fbuf((size_t)(block * nch));
  std::vector<int16_t> ibuf(is_int16 ? (size_t)(block * nch) : 0);

  for (int64_t pos = 0; pos < total; pos += block) {
    const int cnt = (int)std::min(block, total - pos);
    if (is_int16) {
      clip->GetAudio(ibuf.data(), pos, cnt, env);
      for (int i = 0; i < cnt * nch; i++)
        fbuf[i] = ibuf[i] * (1.0f / 32768.0f); // as ConvertAudio int16 -> float
    }
    else
      clip->GetAudio(fbuf.data(), pos, cnt, env);

    bool stop = false;
    for (int c = 0; c < nch; c++) {
      AudioChannelStats& st = r.channels[c];
      uint64_t* h = histogram ? r.hist[c].data() : nullptr;
      double mn = st.min, mx = st.max, sum = 0.0, sumsq = 0.0;
      float pk = st.peak;
      int64_t pk_sample = st.peak_sample;
      int64_t clipped = 0;
      const float* p = fbuf.data() + c;
      for (int s = 0; s < cnt; s++, p += nch) {
        const float x = *p;
        if (x < mn) mn = x;
        if (x > mx) mx = x;
        sum += x;
        sumsq += (double)x * x;
        const float a = std::fabs(x);
        if (a > pk) {
          pk = a;
          pk_sample = pos + s;
        }
        if (x >= clip_level || x <= -1.0f)
          clipped++;
        if (h) {
          uint32_t bits;
          memcpy(&bits, &a, sizeof(bits));
          h[bits >> AUDIO_HIST_SHIFT]++;
        }
      }
      st.min = mn;
      st.max = mx;
      st.sum += sum;
      st.sumsq += sumsq;
      st.peak = pk;
      st.peak_sample = pk_sample;
      st.clipped += clipped;
      if (stop_peak > 0.0f && pk >= stop_peak)
        stop = true;
    }
    r.samples = pos + cnt;
    if (stop)
      break;
  }
}

// The level that at most threshold_percent of the counted samples exceed: upper edge of the histogram bin
// where the count from the top passes the limit, not above the real peak.
static double loose_peak_from_hist(const std::vector<uint64_t>& h, uint64_t n, double threshold_percent, float peak)
{
  const uint64_t allowed = (uint64_t)(threshold_percent / 100.0 * (double)n);
  uint64_t acc = 0;
  for (int b = AUDIO_HIST_BINS - 1; b >= 0; b--) {
    acc += h[b];
    if (acc > allowed) {
      if (b == 0)
        return 0.0; // the bin of zero (and of denormals below 2^-126 * 2^-8): its upper edge is no level
      const uint32_t upper = (uint32_t)(b + 1) << AUDIO_HIST_SHIFT;
      float edge;
      if (upper >= 0x7F800000u)
        edge = INFINITY;
      else
        memcpy(&edge, &upper, sizeof(edge));
      return std::min((double)edge, (double)peak);
    }
  }
  return 0.0;
}

static AVSValue key_value(const char* key, const AVSValue& value)
{
  const AVSValue pair[2] = { AVSValue(key), value };
  return AVSValue(pair, 2);
}

static double to_db(double v)
{
  return 20.0 * std::log10(v); // 0 -> -inf
}

// Array-type AVSValue access in a dictionary style: x = data["peak"]
static AVSValue stats_to_dictionary(const AudioChannelStats& st, uint64_t n, double loose_peak)
{
  const double rms = n > 0 ? std::sqrt(st.sumsq / (double)n) : 0.0;
  const AVSValue items[] = {
    key_value("min", n > 0 ? st.min : 0.0),
    key_value("max", n > 0 ? st.max : 0.0),
    key_value("peak", (double)st.peak),
    key_value("peak_db", to_db(st.peak)),
    key_value("peak_sample", st.peak_sample),
    key_value("rms", rms),
    key_value("rms_db", to_db(rms)),
    key_value("mean", n > 0 ? st.sum / (double)n : 0.0),
    key_value("clipped", st.clipped),
    key_value("loose_peak", loose_peak),
    key_value("loose_peak_db", to_db(loose_peak)),
  };
  return AVSValue(items, (int)(sizeof(items) / sizeof(items[0])));
}

} // namespace

/*****************************
 ***** AudioStats ******
 ******************************/

static AVSValue __cdecl AudioStats_Create(AVSValue args, void*, IScriptEnvironment* env)
{
  PClip clip = args[0].AsClip();
  const VideoInfo& vi_src = clip->GetVideoInfo();
  if (!vi_src.HasAudio())
    env->ThrowError("AudioStats: the clip has no audio");
  check_float_params(args, "AudioStats", { { 1, "threshold" } }, env);
  const double threshold = args[1].AsFloat(0.0);
  if (threshold < 0.0 || threshold > 100.0)
    env->ThrowError("AudioStats: threshold must be between 0 and 100 (percent)");
  const bool per_channel = args[2].AsBool(false);

  // positive full scale of the original type after the int -> float conversion (x / 2^(bits-1))
  float clip_level;
  switch (vi_src.SampleType()) {
  case SAMPLE_INT8:  clip_level = 127.0f / 128.0f; break;
  case SAMPLE_INT16: clip_level = 32767.0f / 32768.0f; break;
  case SAMPLE_INT24: clip_level = 8388607.0f / 8388608.0f; break;
  case SAMPLE_INT32: clip_level = (float)(2147483647.0 / 2147483648.0); break; // 1.0f in float precision
  default:           clip_level = 1.0f; break;
  }

  PClip src = ConvertAudio::Create(clip, SAMPLE_INT16 | SAMPLE_FLOAT, SAMPLE_FLOAT);
  const VideoInfo& vi = src->GetVideoInfo();
  const int nch = vi.AudioChannels();
  const bool histogram = threshold > 0.0;

  AudioScanResult r;
  scan_audio(src, clip_level, histogram, 0.0f, r, env); // full scan

  // all channels together
  AudioChannelStats all;
  std::vector<uint64_t> hist_all;
  if (histogram)
    hist_all.assign(AUDIO_HIST_BINS, 0);
  for (int c = 0; c < nch; c++) {
    const AudioChannelStats& st = r.channels[c];
    all.min = std::min(all.min, st.min);
    all.max = std::max(all.max, st.max);
    all.sum += st.sum;
    all.sumsq += st.sumsq;
    all.clipped += st.clipped;
    if (st.peak > all.peak || (st.peak == all.peak && st.peak > 0.0f && st.peak_sample < all.peak_sample)) {
      all.peak = st.peak;
      all.peak_sample = st.peak_sample;
    }
    if (histogram)
      for (int b = 0; b < AUDIO_HIST_BINS; b++)
        hist_all[b] += r.hist[c][b];
  }
  const uint64_t n_ch = (uint64_t)r.samples;
  const uint64_t n_all = n_ch * nch;
  const double loose_all = histogram ? loose_peak_from_hist(hist_all, n_all, threshold, all.peak) : all.peak;
  AVSValue overall = stats_to_dictionary(all, n_all, loose_all);
  if (!per_channel)
    return overall;

  // per channel: keyed by the speaker names of the channel mask, or by the channel number
  std::vector<const char*> names(nch, nullptr);
  const unsigned int mask = vi.IsChannelMaskKnown() ? vi.GetChannelMask() : 0;
  int bits_set = 0;
  for (unsigned int m = mask; m; m &= m - 1)
    bits_set++;
  if (mask != 0 && bits_set == nch && (mask >> channel_names_size) == 0) {
    int c = 0;
    for (int bit = 0; bit < (int)channel_names_size; bit++)
      if (mask & (1u << bit))
        names[c++] = channel_names[bit].name;
  }
  else {
    for (int c = 0; c < nch; c++)
      names[c] = env->SaveString(std::to_string(c).c_str());
  }

  std::vector<AVSValue> ch_items(nch);
  for (int c = 0; c < nch; c++) {
    const AudioChannelStats& st = r.channels[c];
    const double loose = histogram ? loose_peak_from_hist(r.hist[c], n_ch, threshold, st.peak) : st.peak;
    ch_items[c] = key_value(names[c], stats_to_dictionary(st, n_ch, loose));
  }

  const int n_overall = overall.ArraySize();
  std::vector<AVSValue> items(n_overall + 1);
  for (int i = 0; i < n_overall; i++)
    items[i] = overall[i];
  items[n_overall] = key_value("channels", AVSValue(ch_items.data(), nch));
  return AVSValue(items.data(), (int)items.size());
}

/*****************************
 ***** Normalize audio  ******
 ***** Supports int16,float******
 ******************************/

Normalize::Normalize(PClip _child, float _max_factor, bool _showvalues) :
  GenericVideoFilter(ConvertAudio::Create(_child, SAMPLE_INT16 | SAMPLE_FLOAT, SAMPLE_FLOAT)),
  max_factor(_max_factor),
  max_volume(-1.0f),
  frameno(0),
  showvalues(_showvalues)
{
}



void __stdcall Normalize::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {
  std::lock_guard<std::mutex> lock(audio_mutex); // per instance audio state; video passes unlocked
  if (max_volume < 0.0f) {
    // Find the peak of the whole clip at the first request.
    // int16: nothing exceeds -32768 (1.0), stop reading there; 32767 is not enough, a later -32768 is larger.
    const bool is_int16 = vi.SampleType() == SAMPLE_INT16;
    AudioScanResult r;
    scan_audio(child, is_int16 ? 32767.0f / 32768.0f : 1.0f, false,
      is_int16 ? 1.0f : 0.0f, r, env);
    float peak = 0.0f;
    int64_t peak_sample = 0;
    for (const AudioChannelStats& st : r.channels) {
      if (st.peak > peak || (st.peak == peak && st.peak > 0.0f && st.peak_sample < peak_sample)) {
        peak = st.peak;
        peak_sample = st.peak_sample;
      }
    }
    frameno = vi.FramesFromAudioSamples(peak_sample);
    max_volume = peak;
    if (peak > 0.0f)
      max_factor = max_factor / peak;
    else
      max_factor = 1.0f; // silence: leave it as is
  }

  const int chanXcount = (int)count * vi.AudioChannels();

  if (vi.SampleType() == SAMPLE_INT16) {
    const int factor = (int)(max_factor * 131072.0f + 0.5f);
    child->GetAudio(buf, start, count, env);

#if defined(X86_32) && defined(MSVC)
    const short* endsample = (short*)buf + chanXcount;

    __asm {
          mov	 ecx, [factor]
          mov	 edi, [buf]
          align  16
iloop2:
          movsx	 eax, WORD PTR [edi]		; *samples
          imul	 ecx
          add	 edi, 2						; samples++
          add	 eax, 65536
          adc	 edx, 0

          cmp	 edx, -1					; if (nh < -1) return MIN_SHORT;
          jge	 notnegsat2
          mov	 eax, -32768
          jmp	 saturate2
notnegsat2:
          test	 edx, edx					; if (nh >  0) return MAX_SHORT;
          jle	 notpossat2
          mov	 eax, 32767
          jmp	 saturate2
notpossat2:
          shrd	 eax, edx, 17				; n>>17
saturate2:
          mov	 WORD PTR [edi-2], ax		; *samples

          cmp	 edi, [endsample]
          jl	 iloop2
    }
#else
    short* samples = (short*)buf;
    for (int i = 0; i < chanXcount; ++i) {
      // TODO: This is very slow. Right now, it should just work, we'll optimize later.
      samples[i] = (short)clamp(
        signed_saturated_add64(Int32x32To64(samples[i], factor), 65536) >> 17,
        (int64_t)INT16_MIN,
        (int64_t)INT16_MAX);
    }
#endif // X86_32
  } else if (vi.SampleType() == SAMPLE_FLOAT) {
    SFLOAT* samples = (SFLOAT*)buf;
    child->GetAudio(buf, start, count, env);
    for (int i = 0; i < chanXcount; ++i) {
      samples[i] = samples[i] * max_factor;
    }
  }
}

int __stdcall Normalize::SetCacheHints(int cachehints, int frame_range) {
  AVS_UNUSED(frame_range);

  switch (cachehints) {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  default:
    break;
  }
  return 0;
}

PVideoFrame __stdcall Normalize::GetFrame(int n, IScriptEnvironment* env) {
  if (showvalues) {
    PVideoFrame src = child->GetFrame(n, env);
    env->MakeWritable(&src);
    char text[400];

    float volume, factor;
    int at_frame;
    {
      std::lock_guard<std::mutex> lock(audio_mutex); // set by the first GetAudio
      volume = max_volume; factor = max_factor; at_frame = frameno;
    }
    if (volume < 0) {
      sprintf(text, "Normalize: Result not yet calculated!");
    } else {
      const double maxdb = 20.0 * std::log10(factor); // as AudioStats and AmplifydB
      sprintf(text, "Amplify Factor: %8.4f\nAmplify DB: %8.4f\nAt Frame: %d", factor, maxdb, at_frame);
    }
    env->ApplyMessage(&src, vi, text, vi.width / 4, 0xf0f080, 0, 0);
    return src;
  }
  return child->GetFrame(n, env);

}


AVSValue __cdecl Normalize::Create(AVSValue args, void*, IScriptEnvironment* env) {
  check_float_params(args, "Normalize", { { 1, "volume" } }, env);

  return new Normalize(args[0].AsClip(), args[1].AsFloatf(1.0f), args[2].AsBool(false));}


/*****************************
 ***** Mix audio  tracks ******
 ******************************/

MixAudio::MixAudio(PClip _child, PClip _clip, double _track1_factor, double _track2_factor, IScriptEnvironment* env) :
  GenericVideoFilter(ConvertAudio::Create(_child, SAMPLE_INT16 | SAMPLE_FLOAT, SAMPLE_FLOAT)),
  tempbuffer(NULL),
  track1_factor(int(_track1_factor*131072.0 + 0.5)),
  track2_factor(int(_track2_factor*131072.0 + 0.5)),
  t1factor(float(_track1_factor)),
  t2factor(float(_track2_factor))
{
  clip = ConvertAudio::Create(_clip, vi.SampleType(), vi.SampleType());  // Clip 2 should now be same type as clip 1.
  const VideoInfo vi2 = clip->GetVideoInfo();

  if (vi.audio_samples_per_second != vi2.audio_samples_per_second)
    env->ThrowError("MixAudio: Clips must have same sample rate! Use ResampleAudio()!");  // Could be removed for fun :)

  if (vi.AudioChannels() != vi2.AudioChannels())
    env->ThrowError("MixAudio: Clips must have same number of channels! Use ConvertToMono() or MergeChannels()!");

  tempbuffer_size = 0;
}


void __stdcall MixAudio::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {
  std::lock_guard<std::mutex> lock(audio_mutex); // per instance audio state; video passes unlocked
  if (tempbuffer_size < count)
  {
    if (tempbuffer_size)
      delete[] tempbuffer;

    tempbuffer = new signed char[(size_t)(count * vi.BytesPerAudioSample())];
    tempbuffer_size = (int)count;
  }

  child->GetAudio(buf, start, count, env);
  clip->GetAudio(tempbuffer, start, count, env);
  unsigned channels = vi.AudioChannels();

  if (vi.SampleType()&SAMPLE_INT16) {
#if defined(X86_32) && defined(MSVC)
    const short* tbuffer = (short*)tempbuffer;
    const short* endsample = (short*)buf + unsigned(count)*channels;
    const int t1_factor = track1_factor;
    const int t2_factor = track2_factor;

    __asm {
      push   ebx
          mov	 edi, [buf]
          mov	 esi, [tbuffer]
          align  16
iloop3:
          movsx	 eax, WORD PTR [edi]		; *samples
          add	 edi, 2						; samples++
          imul	 [t1_factor]
          mov	 ebx, 65536
          xor	 ecx, ecx
      add    ebx, eax
          movsx	 eax, WORD PTR [esi]		; *clip_samples
      adc    ecx, edx
          imul	 [t2_factor]
          add	 esi, 2						; clip_samples++
          add	 eax, ebx
          adc	 edx, ecx

          cmp	 edx, -1					; if (nh < -1) return MIN_SHORT;
          jge	 notnegsat3
          mov	 eax, -32768
          jmp	 saturate3
notnegsat3:
          test	 edx, edx					; if (nh >  0) return MAX_SHORT;
          jle	 notpossat3
          mov	 eax, 32767
          jmp	 saturate3
notpossat3:
          shrd	 eax, edx, 17				; n>>17
saturate3:
          mov	 WORD PTR [edi-2], ax		; *samples

          cmp	 edi, [endsample]
          jl	 iloop3
      pop    ebx
    }
#else
    short* samples = (short*)buf;
    short* clip_samples = (short*)tempbuffer;
    for (unsigned i = 0; i < unsigned(count)*channels; ++i) {
      samples[i] = (short)clamp(
        signed_saturated_add64(signed_saturated_add64(Int32x32To64(samples[i], track1_factor), Int32x32To64(clip_samples[i], track2_factor)), 65536) >> 17,
        (int64_t)INT16_MIN,
        (int64_t)INT16_MAX);
    }
#endif
  } else if (vi.SampleType()&SAMPLE_FLOAT) {
    SFLOAT* samples = (SFLOAT*)buf;
    const SFLOAT* clip_samples = (SFLOAT*)tempbuffer;
    for (unsigned i = 0; i < unsigned(count)*channels; ++i) {
        samples[i] = (samples[i] * t1factor) + (clip_samples[i] * t2factor);
    }
  }
}

int __stdcall MixAudio::SetCacheHints(int cachehints, int frame_range) {
  AVS_UNUSED(frame_range);

  switch (cachehints) {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  default:
    break;
  }
  return 0;
}

AVSValue __cdecl MixAudio::Create(AVSValue args, void*, IScriptEnvironment* env) {
  check_float_params(args, "MixAudio", { { 2, "clip1_factor" }, { 3, "clip2_factor" } }, env);
  double track1_factor = args[2].AsDblDef(0.5);
  double track2_factor = args[3].AsDblDef(1.0 - track1_factor);
  return new MixAudio(args[0].AsClip(), args[1].AsClip(), track1_factor, track2_factor, env);
}



/********************************
 *******   Resample Audio   ******
 *******************************/

static int Amasktab[Amask+1];
static SFLOAT fAmasktab[Amask+1];

ResampleAudio::ResampleAudio(PClip _child, int _target_rate_n, int _target_rate_d, IScriptEnvironment*)
    : GenericVideoFilter(ConvertAudio::Create(_child, SAMPLE_INT16 | SAMPLE_FLOAT, SAMPLE_FLOAT)),
      factor(_target_rate_n / (double(_target_rate_d) * vi.audio_samples_per_second))
{
  srcbuffer  = 0;
  fsrcbuffer = 0;

  if (vi.audio_samples_per_second == 0) {
    skip_conversion = true;
    return ;
  }

  // To avoid overflow, implement as (A*B+C/2)/C = (A/C)*B + ((A%C)*B+C>>1)/C
  const int64_t den = Int32x32To64(_target_rate_d, vi.audio_samples_per_second);
  const int64_t num_audio_samples = (vi.num_audio_samples/den) * _target_rate_n + ((vi.num_audio_samples%den)*_target_rate_n + (den>>1))/den;

  if (vi.num_audio_samples == num_audio_samples) {
    skip_conversion = true;
    return ;
  }
  skip_conversion = false;
  vi.num_audio_samples = num_audio_samples;
  vi.audio_samples_per_second = (_target_rate_n + (_target_rate_d>>1))/_target_rate_d;

  if (vi.IsSampleType(SAMPLE_INT16)) {
  double dLpScl = 0.0;

  // Load interpolate ratio table
  for (int i=0; i<=Amask; i++)
      Amasktab[i] = (i<<16) | (Amask+1-i);   /* a is between 0 and 1 */

  // generate filter coefficients
  makeFilter(Imp, dLpScl, Nwing, 0.90, 9);
  Imp[Nwing] = 0; // for "interpolation" beyond last coefficient

  /* Account for increased filter gain when using factors less than 1 */
  if (factor < 1)
    dLpScl = dLpScl * factor;

  // Attenuate resampler scale factor by 0.95 to reduce probability of clipping
  LpScl = int(dLpScl * 0.95 + 0.5);

  // Scale guard bits so intermediate result fits in short
  mNhg   = Nhg;
  while (dLpScl < 16384.0) {
    dLpScl *= 2.0;
    mNhg += 1;
  }
  mLpScl = int(dLpScl + 0.5);   // Must be 16384 <= mLpScl <= 32767
  }
  else { // SAMPLE_FLOAT

  // Load interpolate ratio table
  for (int i=0; i<=Amask; i++)
    fAmasktab[i] = float(i) / (Amask+1);   /* a is between 0 and 1 */

  /* Account for increased filter gain when using factors less than 1 */
  if (factor < 1)
    makeFilter(fImp, factor, Nwing, 0.90, 9);  // generate filter coefficients
  else
    makeFilter(fImp, 1.0,    Nwing, 0.90, 9);  // generate filter coefficients

  fImp[Nwing] = 0.0; // for "interpolation" beyond last coefficient

  }

  /* Calc reach of LP filter wing & give some creeping room */
  Xoff = int(((Nmult + 1) / 2.0) * max(1.0, 1.0 / factor)) + 10;

  /* The previous algorithm was causing quite a noticable click or pop at the
   * end of each mouthful due to accumulated creep between pos+N*dtb at the
   * end of one call to (start/factor*(1<<Np)+0.5) in the next.
   */
  double dt = (1 << Np) / factor;              /* Output sampling period          */
  dtb = int(dt);                               /* Yes! Truncated not rounded      */
  dt -= dtb;                                   /* 0 <= SamplingPeriodDeficit < 1  */
  dtbe = unsigned((1u << 31) * dt + 0.5);      /* Prevent creep, bump dtb every (2^31)/dtbe samples */

  double dh = min(double(Npc), factor * Npc);  /* Filter sampling period */
  dhb = int(dh * (1 << Na) + 0.5);
}


void __stdcall ResampleAudio::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {
  std::lock_guard<std::mutex> lock(audio_mutex); // per instance audio state; video passes unlocked
  if (skip_conversion) {
    child->GetAudio(buf, start, count, env);
    return ;
  }
  auto src_start = int64_t(((long double)start           / factor) * (1 << Np) + 0.5);
  auto src_end   = int64_t(((long double)(start + count) / factor) * (1 << Np) + 0.5);
  const int64_t source_samples = ((src_end - src_start) >> Np) + 2 * Xoff + 1;
  const int source_bytes = (int)vi.BytesFromAudioSamples(source_samples);

  // The output depends slightly on how the audio is requested (chunk sizes, seeks, audio cache on/off).
  // Each request starts from the rounded phase of 'start' and resets the creep correction (dtberror = 0);
  // within a request the phase advances by dtb and is corrected in jumps. So two read patterns can be
  // 1 phase step (2^-Np input sample) apart, each within 1 step of the exact position. The difference is
  // at or below the precision of the filter itself (48 -> 44.1 kHz sine: -93 dBFS vs -92 dBFS error to an
  // exact sine at 440 Hz, -84 vs -79 dBFS at 15 kHz); not bit-identical. Deriving the start phase and
  // dtberror from the absolute output position would make it chunk-independent.
  int64_t pos = (int(src_start & Pmask)) + (Xoff << Np);
  short ch = (short)vi.AudioChannels();
  unsigned dtberror = 0;

  if (vi.IsSampleType(SAMPLE_INT16)) {

  if (!srcbuffer || source_bytes > srcbuffer_size) {
    delete[] srcbuffer;
    srcbuffer = new short[source_bytes >> 1];
    srcbuffer_size = source_bytes;
    last_samples= 0;
    last_start = 0;
  }

  const int offset = int((src_start >> Np) - Xoff - last_start);  // Difference from last time
  last_start = (src_start >> Np) - Xoff;                          // Start for next time

  int overlap = int(last_samples - offset);                       // How many samples already fetched
  if ((offset < 0) || (overlap <= 0))                             // Is there any overlap?
    overlap = 0;
  else if (offset > 0)                                            // Yes, move to start of buffer
    memmove(srcbuffer, srcbuffer+offset*ch, overlap*ch<<1);       // overlapping ranges: memcpy is UB

  last_samples= max<int64_t>(overlap, source_samples);                     // Samples for next time

    if (source_samples-overlap > 0)                                 // Get the rest of the source samples
    child->GetAudio(&srcbuffer[overlap*ch], last_start+overlap, source_samples-overlap, env);

  short* dst = (short*)buf;

  short* dst_end = &dst[count * ch];

#ifdef INTEL_INTRINSICS
#if defined(X86_32) && defined(MSVC_PURE)
  if (env->GetCPUFlags() & CPUF_MMX)
  {
    static const int r_Na     = 1 << (Na-1);
    static const int r_Nhxn   = 1 << (Nhxn-1);
    static const int r_NLpScl = 1 << (NLpScl-1);
    const int inc = ch * sizeof(short);
    int posNp = int(pos >> Np);

// MM7 - Accumulate the left/right wing inner product of the current sample pair
// MM6 - Rounding constant 1 << (Na-1),       (64)
// MM5 - Rounding constant 1 << (Nhxn-1),   (8192)
// MM4 - Scaled scaling factor, mLpScl
// MM3 - Rounding constant 1 << (NLpScl-1), (4096)
// MM2 - Scaled number of guard bits, mNhg

    __asm {
    movd       mm6, [r_Na]          ; 1 << (Na - 1)
    movd       mm5, [r_Nhxn]        ; 1 << (Nhxn - 1)
    punpckldq  mm6, mm6             ; 00000040 00000040
    mov        eax, this
    punpckldq  mm5, mm5             ; 00002000 00002000
    movd       mm4, [eax].mLpScl    ; 00000000 LpScl
    movd       mm3, [r_NLpScl]      ; 1 << (NLpScl-1)
    punpckldq  mm4, mm4             ; LpScl | LpScl
    movd       mm2, [eax].mNhg      ; Number of guard bits
    punpckldq  mm3, mm3             ; 00001000 00001000
    }

    while (dst < dst_end) {
    for (int q = 0; q < ch; q+=2) { // do 2 channels at once
      bool single = (q+1 >= ch);
      short* Xp = &srcbuffer[posNp * ch];

      __asm pxor mm7, mm7;  // 2 channel samples are accumulated in MM7

      FilterUD_mmx(Xp + ch + q, (unsigned)(-pos) & Pmask,  inc, dhb, Imp, Nwing);  /* Perform right-wing inner product */
      FilterUD_mmx(Xp      + q, (unsigned)( pos) & Pmask, -inc, dhb, Imp, Nwing);  /* Perform left-wing inner product */

      __asm {
        psrad      mm7, mm2              ; scaled Nhg guard bits
         mov       eax, [dst]
      pmaddwd    mm7, mm4              ; Normalize for unity filter gain
       test      byte ptr[single], 1   ; doing 1 sample or 2 samples?
      paddd      mm7, mm3              ; round
       jnz       dosingle
      psrad      mm7, NLpScl           ; strip guard bits
       add       eax, 4                ; dst+=2
      packssdw   mm7, mm7              ; pack with signed saturation ready for output
       mov       [dst], eax
      movd       [eax-4], mm7          ; deposit 2 output samples
       jmp       done1
      align      16
dosingle:
      psrad      mm7, NLpScl           ; strip guard bits
       add       eax, 2                ; dst+=
      packssdw   mm7, mm7              ; pack with signed saturation ready for output
       mov       [dst], eax
      movd       edx, mm7
      mov        [eax-2], dx           ; deposit 1 output sample
      align      16
done1:
      }
    } // for (int q = 0
    __asm { // Don't be a creep ;-)
      mov       edx, this
       mov      eax, dtberror            ; time increment error accumulator
      mov       ecx, [edx].dtb           ; time increment
       add      eax, [edx].dtbe          ; add error per cycle
      mov       edx, dword ptr pos+4
       cmp      eax, 0x80000000          ; accumulated 1 full error yet?
       jb       nofix
      inc       ecx                      ; += 1
       sub      eax, 0x80000000          ; -= 1 full error
nofix:
      add       ecx, dword ptr pos       ; Move to next sample
       mov      dtberror, eax
      adc       edx, 0
       mov      dword ptr pos, ecx
      shrd      ecx, edx, Np             ; posNp = pos >> Np
       mov      dword ptr pos+4, edx
      mov       posNp, ecx
    }
    } // while (dst
    __asm emms;
  }
  else
#endif // X86_32
#endif
  {
    while (dst < dst_end) {
    for (int q = 0; q < ch; q++) {
      short* Xp = &srcbuffer[(pos >> Np) * ch];
#if 1
      int64_t v64 = FilterUD(Xp + q, (short)(pos & Pmask), - ch);  /* Perform left-wing inner product  */
      v64 += FilterUD(Xp + ch + q, (short)(( -pos) & Pmask), ch);  /* Perform right-wing inner product */
          v64 += 1 << (Nh - 1);                                        /* Round only once!                 */
      int v32 = int(v64 >> Nh);                                    /* Make guard bits once!            */
      v32 *= LpScl;                                                /* Normalize for unity filter gain  */
      *dst++ = IntToShort(v32, NLpScl);                            /* strip guard bits, deposit output */
#else
      int v = FilterUD(Xp + q, (short)(pos & Pmask), - ch);  /* Perform left-wing inner product */
      v += FilterUD(Xp + ch + q, (short)(( -pos) & Pmask), ch);  /* Perform right-wing inner product */
      v >>= Nhg;      /* Make guard bits */
      v *= LpScl;     /* Normalize for unity filter gain */
      *dst++ = IntToShort(v, NLpScl);   /* strip guard bits, deposit output */
#endif
    }
    if ((dtberror += dtbe) >= (1u << 31)) { // Don't be a creep ;-)
      dtberror -= (1u << 31);
      pos += dtb + 1;   /* Move to next sample by time increment + error adjustment */
    }
    else {
      pos += dtb;       /* Move to next sample by time increment */
    }
    }
  }
  }
  else { // SAMPLE_FLOAT

  if (!fsrcbuffer || source_bytes > srcbuffer_size) {
    delete[] fsrcbuffer;
    fsrcbuffer = new SFLOAT[source_bytes >> 2];
    srcbuffer_size = source_bytes;
    last_samples= 0;
    last_start = 0;
  }

  const int offset = int((src_start >> Np) - Xoff - last_start);
  last_start = (src_start >> Np) - Xoff;

  int overlap = int(last_samples - offset);
  if ((offset < 0) || (overlap <= 0))
    overlap = 0;
  else if (offset > 0)
    memmove(fsrcbuffer, fsrcbuffer+offset*ch, overlap*ch<<2); // overlapping ranges: memcpy is UB
  last_samples= max<int64_t>(overlap, source_samples);

    if (source_samples-overlap > 0)
    child->GetAudio(&fsrcbuffer[overlap*ch], last_start+overlap, source_samples-overlap, env);

  SFLOAT* dst = (SFLOAT*)buf;

  SFLOAT* dst_end = &dst[count * ch];

  while (dst < dst_end) {
    for (int q = 0; q < ch; q++) {
    SFLOAT* Xp = &fsrcbuffer[(pos >> Np) * ch];
    SFLOAT v = FilterUD(Xp +      q, (short)(   pos  & Pmask), - ch);  /* Perform left-wing inner product */
    v       += FilterUD(Xp + ch + q, (short)(( -pos) & Pmask),   ch);  /* Perform right-wing inner product */
    *dst++ = v;     /* deposit output */
    }
    if ((dtberror += dtbe) >= (1u << 31)) { // Don't be a creep ;-)
    dtberror -= (1u << 31);
    pos += dtb + 1;   /* Move to next sample by time increment + error adjustment */
    }
    else {
    pos += dtb;       /* Move to next sample by time increment */
    }
  }

  }
}

int __stdcall ResampleAudio::SetCacheHints(int cachehints, int frame_range) {
  AVS_UNUSED(frame_range);

  switch (cachehints) {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  default:
    break;
  }
  return 0;
}

AVSValue __cdecl ResampleAudio::Create(AVSValue args, void*, IScriptEnvironment* env) {
  return new ResampleAudio(args[0].AsClip(), args[1].AsInt(), args[2].AsInt(1), env);
}


#ifdef INTEL_INTRINSICS
#if defined(X86_32) && defined(MSVC_PURE)

// FilterUD MMX SAMPLE_INT16 Version -- approx 3.25 times faster than original (2.4x than new)
/*
 * MMx registers transfered across calls
 * MM7 - Accumulate the left/right wing inner product of the current sample pair
 * MM6 - Rounding constant 1 << (Na-1),     (64)
 * MM5 - Rounding constant 1 << (Nhxn-1), (8192)
 *
 * Uses MM0, MM1
 */
#pragma warning( push )
#pragma warning (disable: 4799)   //function '...' has no EMMS instruction

void FilterUD_mmx(short *Xp, unsigned Ph, int _inc, int _dhb, short *p_Imp, unsigned End) {

  unsigned Ho  = (Ph * (unsigned)_dhb) >> Np;

  if (_inc > 0) {   // If doing right wing drop extra coeff, so when Ph is
    End--;          // 0.5, we don't do one too many mult's
    if (Ph == 0)    // If the phase is zero then we've already skipped the
      Ho += _dhb;   // first sample, so we must also skip ahead in Imp[]
  }
__asm {
  mov			edi,[Xp]
  mov			esi,[Ho]
  mov			ecx,[p_Imp]

  mov			edx,esi		; Fold into end for improved pairing
  mov			eax,Amask
  shr			edx,Na				; Ho >> Na
  and			eax,esi				; Ho & Amask
  cmp			edx,[End]
  movd		mm1,Amasktab[eax*4]	; 0000 0000 eax 128-eax
  jae			donone

  align		16
loop1:
   movd		mm0,[ecx+edx*2]		; 0000 0000 Imp[Ho>>Na7+1] Imp[Ho>>Na7]
  add			esi,[_dhb]			; Ho += dhb
   pmaddwd	mm0,mm1				; 00000000 Imp[h+1]*a + Imp[h]*(128-a)
  movd		mm1,[edi]			; 0000 0000 *(Xp+1) *Xp
   paddd		mm0,mm6				; += round
  add			edi,[_inc]			; Xp += Inc
   pslld      mm0,16-Na			; <<= 16-Na
  mov			eax,Amask
   psrld		mm0,16				; 0000 0000 0000 coeff
  punpcklwd	mm1,mm1				; *(Xp+1) *(Xp+1) *Xp *Xp
   mov 		edx,esi
  punpckldq	mm0,mm0				; 0000 coeff 0000 coeff
   and		eax,esi				; Ho & Amask
  pmaddwd		mm0,mm1				; *(Xp+1)*coeff | *Xp*coeff
   shr		edx,Na				; Ho >> Na
  paddd		mm0,mm5				; += round
   movd		mm1,Amasktab[eax*4]	; 0000 0000 eax 128-eax
  psrad		mm0,Nhxn			; >>=Nhxn
   cmp		edx,[End]
  paddd		mm7,mm0				; v += t
   jb			loop1
donone:
  }
}
#pragma warning( pop )
#endif // X86_32
#endif


// FilterUD SAMPLE_INT16 Version
int64_t ResampleAudio::FilterUD(short *Xp, short Ph, short Inc) {
  int64_t v = 0;
  unsigned Ho = (Ph * (unsigned)dhb) >> Np;
  unsigned End = Nwing;

  if (Inc > 0)          /* If doing right wing...              */
  {                     /* ...drop extra coeff, so when Ph is  */
    End--;              /*    0.5, we don't do too many mult's */
    if (Ph == 0)        /* If the phase is zero...             */
      Ho += dhb;        /* ...then we've already skipped the   */
  }                     /*    first sample, so we must also    */
                        /*    skip ahead in Imp[] and ImpD[]   */
  while ((Ho >> Na) < End) {
    int t = Imp[Ho >> Na];                              /* Get IR sample */
#if 1
  // It's 37% faster and more accurate to accumulate 64 bits
  // than stuffing around testing, rounding and shifting
    const int a = Ho & Amask;                           /* a is logically between 0 and 1 */
    const int r = 1 << (Na-1);                          /* Round */
    t += ((int(Imp[(Ho>>Na)+1]) - t) * a + r) >> Na;    /* t is now interp'd filter coeff */
    t *= *Xp;                                           /* Mult coeff by input sample */
#else
    int a = Ho & Amask;   /* a is logically between 0 and 1 */
    t += ((int(Imp[(Ho >> Na) + 1]) - t) * a) >> Na; /* t is now interp'd filter coeff */
    t *= *Xp;     /* Mult coeff by input sample */
    if (t & 1 << (Nhxn - 1))  /* Round, if needed */
      t += 1 << (Nhxn - 1);
    t >>= Nhxn;       /* Leave some guard bits, but come back some */
#endif
    v += t;           /* The filter output */
    Ho += dhb;        /* IR step */
    Xp += Inc;        /* Input signal step. NO CHECK ON BOUNDS */
  }
  return (v);
}

// FilterUD SAMPLE_FLOAT Version  -- Approx same speed as new int16 and SSRC on P4 (40% on P2)
SFLOAT ResampleAudio::FilterUD(SFLOAT *Xp, short Ph, short Inc) {
  SFLOAT v = 0;
  unsigned Ho = (Ph * (unsigned)dhb) >> Np;
  unsigned End = Nwing;
  if (Inc > 0)        /* If doing right wing...              */
  {                   /* ...drop extra coeff, so when Ph is  */
    End--;            /*    0.5, we don't do too many mult's */
    if (Ph == 0)      /* If the phase is zero...             */
      Ho += dhb;      /* ...then we've already skipped the   */
  }                   /*    first sample, so we must also    */
                      /*    skip ahead in fImp[]             */
  while ((Ho >> Na) < End) {
    SFLOAT t = fImp[Ho >> Na];      /* Get IR sample */
    t += (fImp[(Ho >> Na) + 1] - t) * fAmasktab[Ho & Amask]; /* t is now interpolated filter coeff */
    t *= *Xp;         /* Mult coeff by input sample */
    v += t;           /* The filter output */
    Ho += dhb;        /* IR step */
    Xp += Inc;        /* Input signal step. NO CHECK ON BOUNDS */
  }
  return (v);
}




/********************************
 *******   Helper methods *******
 ********************************/

double Izero(double x) {
  double sum, u, halfx, temp;
  int n;

  sum = u = n = 1;
  halfx = x / 2.0;
  do {
    temp = halfx / (double)n;
    n += 1;
    temp *= temp;
    u *= temp;
    sum += u;
  } while (u >= IzeroEPSILON*sum);
  return (sum);
}


void LpFilter(double c[], int N, double frq, double Beta, int Num) {
  int i;

  /* Calculate ideal lowpass filter impulse response coefficients: */
  c[0] = 2.0 * frq;
  const double PIdivNum  = PI / Num;
  for (i = 1; i < N; i++) {
    const double temp = PIdivNum * i;
    c[i] = sin(2.0 * temp * frq) / temp; /* Analog sinc function, cutoff = frq */
  }

  /*
   * Calculate and Apply Kaiser window to ideal lowpass filter.
   * Note: last window value is IBeta which is NOT zero.
   * You're supposed to really truncate the window here, not ramp
   * it to zero. This helps reduce the first sidelobe.
   */
  const double IBeta = 1.0 / Izero(Beta);
  const double inm1 = 1.0 / (N - 1);
  for (i = 1; i < N; i++) {
    const double temp = i * inm1;
    c[i] *= Izero(Beta * sqrt(1.0 - temp * temp)) * IBeta;
  }
}


/* ERROR return codes:
 *    0 - no error
 *    1 - Nwing too large (Nwing is > MAXNWING)
 *    2 - Froll is not in interval [0:1)
 *    3 - Beta is < 1.0
 *
 */

// makeFilter SAMPLE_INT16 Version
int makeFilter( short Imp[], double &dLpScl, unsigned short Nwing, double Froll, double Beta) {
  static const int MAXNWING = 8192;
  static double ImpR[MAXNWING];

  double DCgain, Scl, Maxh;
  short Dh;
  int i;

  if (Nwing > MAXNWING)                      /* Check for valid parameters */
    return (1);
  if ((Froll <= 0) || (Froll > 1))
    return (2);
  if (Beta < 1)
    return (3);

  /*
   * Design Kaiser-windowed sinc-function low-pass filter
   */
  LpFilter(ImpR, (int)Nwing, 0.5*Froll, Beta, Npc);

  /* Compute the DC gain of the lowpass filter, and its maximum coefficient
   * magnitude. Scale the coefficients so that the maximum coeffiecient just
   * fits in Nh-bit fixed-point, and compute LpScl as the NLpScl-bit (signed)
   * scale factor which when multiplied by the output of the lowpass filter
   * gives unity gain. */
  DCgain = 0;
  Dh = Npc;                       /* Filter sampling period for factors>=1 */
  for (i = Dh; i < Nwing; i += Dh)
    DCgain += ImpR[i];
  DCgain = 2 * DCgain + ImpR[0];    /* DC gain of real coefficients */

  for (Maxh = i = 0; i < Nwing; i++)
    Maxh = max(Maxh, fabs(ImpR[i]));

  Scl = ((1 << (Nh - 1)) - 1) / Maxh;     /* Map largest coeff to 16-bit maximum */
  dLpScl = fabs((1 << (NLpScl + Nh)) / (DCgain * Scl));

  /* Scale filter coefficients for Nh bits and convert to integer */
  if (ImpR[0] < 0)                /* Need pos 1st value for LpScl storage */
    Scl = -Scl;
  for (i = 0; i < Nwing; i++)         /* Scale & round them */
    Imp[i] = short(ImpR[i] * Scl + 0.5);

  return (0);
}


// makeFilter SAMPLE_FLOAT Version
int makeFilter( SFLOAT fImp[], double dLpScl, unsigned short Nwing, double Froll, double Beta) {
  static const int MAXNWING = 8192;
  static double ImpR[MAXNWING];

  double DCgain, Scl;
  int i;

  if (Nwing > MAXNWING)                      /* Check for valid parameters */
    return (1);
  if ((Froll <= 0) || (Froll > 1))
    return (2);
  if (Beta < 1)
    return (3);

  /*
   * Design Kaiser-windowed sinc-function low-pass filter
   */
  LpFilter(ImpR, (int)Nwing, 0.5*Froll, Beta, Npc);

  /* Compute the DC gain of the lowpass filter, and its maximum coefficient
   * magnitude. Scale the coefficients so that the maximum coeffiecient just
   * fits in Nh-bit fixed-point, and compute LpScl as the NLpScl-bit (signed)
   * scale factor which when multiplied by the output of the lowpass filter
   * gives unity gain. */
  DCgain = 0;
  /* Npc is filter sampling period for factors>=1 */
  for (i = Npc; i < Nwing; i += Npc)
    DCgain += ImpR[i];
  DCgain = 2 * DCgain + ImpR[0];    /* DC gain of real coefficients */

  Scl = dLpScl / DCgain;

  /* Scale filter coefficients for unity gain and convert to float */
  if (ImpR[0] < 0)                /* Need pos 1st value for LpScl storage */
    Scl = -Scl;
  for (i = 0; i < Nwing; i++)         /* Scale them */
    fImp[i] = (SFLOAT)(ImpR[i] * Scl);

  return (0);
}
