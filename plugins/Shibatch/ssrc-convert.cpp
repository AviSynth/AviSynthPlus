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

#include "ssrc-convert.h"
#include <avs/config.h>
#include <algorithm>
#include <cstring>
#include <numeric>
#ifdef AVS_WINDOWS
#include <avs/win.h>
#endif


/******************************************
 *******   Resample Audio using SSRC******
 *****************************************/


SSRC::SSRC(PClip _child, int _target_rate, bool _fast, IScriptEnvironment* env)
  : GenericVideoFilter(_child), target_rate(_target_rate), fast(_fast)
{
  srcbuffer = nullptr;  // If constructor should return
  res = nullptr;

  if ((target_rate==vi.audio_samples_per_second)||(vi.audio_samples_per_second==0)) {
		skip_conversion=true;
		return;
	}

  skip_conversion = false;
  source_rate = vi.audio_samples_per_second;

  factor = double(target_rate) / vi.audio_samples_per_second;
  vi.num_audio_samples = (vi.num_audio_samples * target_rate + vi.audio_samples_per_second - 1) / vi.audio_samples_per_second; // Ceil

  res = SSRC_create(source_rate, target_rate, vi.AudioChannels(), 2,1, fast);

  if (!res)
    env->ThrowError("SSRC: could not resample between the two samplerates.");

  input_samples = source_rate;  // We convert one second of input per loop.
  vi.audio_samples_per_second = target_rate;
  srcbuffer = new SFLOAT[vi.AudioChannels() * input_samples];

  for(int i=0; i<vi.AudioChannels() * input_samples; i++)  // We stuff one second into the input (preroll)
    srcbuffer[i] = 0.0f;

  next_sample = -target_rate;
  inputReadOffset = 0;
  res->Write(srcbuffer, input_samples * vi.AudioChannels());

  // 4 seconds of output history: readers that are behind (a host reading the audio while a filter
  // requests it in GetFrame, Prefetch threads) are served from it instead of a restart.
  hist.Init((int64_t)target_rate * 4, vi.AudioChannels());
  hist.Reset(next_sample, 0); // silence preroll from -1 s; the stream starts at 0
}

 /***************************************
 * Implementation notes:
 * - For some strange reason SSRC delivers a
 * loud click in the very beginning of the sample.
 *   Therefore we preroll a second of audio whenever
 * a new instance is created.
 ****************************************/


void __stdcall SSRC::GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env)
{
  std::lock_guard<std::mutex> lock(audio_mutex); // the state below: one call at a time; video is not locked
  if (skip_conversion) {
		child->GetAudio(buf, start, count, env);
		return;
	}

  // At most one second per piece: the resampler counts samples in int, a huge request would overflow.
  // The pieces continue each other, so this costs nothing.
  const int nch = vi.AudioChannels();
  SFLOAT* out = (SFLOAT*)buf;
  try {
    while (count > 0) {
      const int64_t n = std::min(count, (int64_t)target_rate);
      GetAudioPiece(out, start, n, env);
      out += n * nch;
      start += n;
      count -= n;
    }
  }
  catch (...) {
    // A child error can leave the resampler half fed: restart on the next request
    force_restart = true;
    hist.Reset(next_sample, next_sample);
    throw;
  }
}

void SSRC::GetAudioPiece(void* buf, int64_t start, int64_t count, IScriptEnvironment* env)
{
  const int nch = vi.AudioChannels();

  // Behind the resampler, but inside the output history: copy, no restart
  if (start < next_sample && hist.Has(start)) {
    const int64_t n = std::min(count, next_sample - start);
    hist.Read((SFLOAT*)buf, start, n);
    if (n == count)
      return;
    buf = (SFLOAT*)buf + n * nch; // the rest continues from next_sample
    start += n;
    count -= n;
  }

  count *= nch;   // This is how SSRC keeps count. We'll do the same

  if (start != next_sample || force_restart) {  // Reset on seek
    bool skip_restart = false;

    if (start > next_sample && !force_restart) { // Don't seek if within 10 sec, but skip
      if ((next_sample + (int64_t)target_rate * 10) > start) { // output samples
        skip_restart = true;
      }
    }

    if (!skip_restart)  {
      // Restart one second before 'start' (preroll), on a sample where the input and output grids meet:
      // every target_rate/gcd output samples are exactly source_rate/gcd input samples. Then the
      // new resampler has the same phase as a sequential read; otherwise the output after a seek was
      // shifted by up to one input sample.
      const int64_t rate_gcd = std::gcd(source_rate, target_rate);
      const int64_t out_step = target_rate / rate_gcd;
      const int64_t in_step = source_rate / rate_gcd;
      const int64_t preroll_start = start - target_rate;
      const int64_t steps = preroll_start >= 0 ? preroll_start / out_step : -((out_step - 1 - preroll_start) / out_step); // floor
      inputReadOffset = steps * in_step;
      delete res; // the old resampler + buffers, leaked on every seek fixed in 3.7.7
      res = SSRC_create(source_rate, target_rate, vi.AudioChannels(), 2, 1, fast);
      if (!res)
        env->ThrowError("SSRC: could not resample between the two samplerates.");
      _RPT2(0, "SSRC: Resetting position. Next_sample: %d. Start:%d.!\n", (int)next_sample, (int)start);
      next_sample = steps * out_step; // the skip below discards the preroll up to 'start'
      hist.Reset(next_sample, next_sample + target_rate); // the preroll second is the warm-up
      force_restart = false;
    }
  }


  // GetBuffer reports the available output in SFLOAT units, not in bytes
  const int ssrc_samples_tbr = int(count);
  bool buffer_full = false;


  if (next_sample < start) { // Skip
    int skip_count = int(start - next_sample) * vi.AudioChannels();
    _RPT1(0,"SSRC: Skipping %u samples", skip_count);
    do {
      int ssrc_samples_av;
      res->GetBuffer(&ssrc_samples_av);

      if (ssrc_samples_av < skip_count) {  // We don't have enough samples - feed more.

        child->GetAudio(srcbuffer, inputReadOffset, input_samples, env);
        inputReadOffset += input_samples;

        res->Write(srcbuffer, input_samples * vi.AudioChannels());

      } else {  // Now we have enough data
        hist.Append(res->GetBuffer(&ssrc_samples_av), skip_count / nch);
        res->Read(skip_count);
        next_sample = start;
        buffer_full = true;
      }
    } while (!buffer_full);

    buffer_full = false;
  }


  do {
    int ssrc_samples_av;
    SFLOAT* ssrc_samples = res->GetBuffer(&ssrc_samples_av);

    if (ssrc_samples_av < ssrc_samples_tbr) {  // We don't have enough samples - feed more.

      child->GetAudio(srcbuffer, inputReadOffset, input_samples, env);
      inputReadOffset += input_samples;
      res->Write(srcbuffer, input_samples * vi.AudioChannels());

    } else {  // Now we have enough data

      memcpy(buf, ssrc_samples, (size_t)ssrc_samples_tbr * sizeof(SFLOAT));
      hist.Append(ssrc_samples, count / nch);
      res->Read((unsigned int)count);
      buffer_full = true;
    }

  } while (!buffer_full);
  next_sample = start + (count/vi.AudioChannels());

}

AVSValue __cdecl Create_SSRC(AVSValue args, void*, IScriptEnvironment* env) {

  PClip clip = args[0].AsClip();

  if (!clip->GetVideoInfo().HasAudio())
    env->ThrowError("Input clip does not have audio.");

  if (!(clip->GetVideoInfo().SampleType()&SAMPLE_FLOAT))
    env->ThrowError("Input audio sample format to SSRC must be float.");

  return new SSRC(args[0].AsClip(), args[1].AsInt(), args[2].AsBool(true), env);
}
