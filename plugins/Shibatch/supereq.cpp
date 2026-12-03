/******************************************************
SuperEQ written by Naoki Shibata  shibatch@users.sourceforge.net

Shibatch Super Equalizer is a graphic and parametric equalizer plugin
for winamp. This plugin uses 16383th order FIR filter with FFT algorithm.
It's equalization is very precise. Equalization setting can be done
for each channel separately.


Homepage : http://shibatch.sourceforge.net/
e-mail   : shibatch@users.sourceforge.net

Some changes are from foobar2000 (www.foobar2000.org):

Copyright (c) 2001-2003, Peter Pawlowski
All rights reserved.

Other changes are:

Copyright (c) 2003, Klaus Post

*******************************************************/

#include <math.h>
#include "supereq.h"
#include "paramlist.h"
#include "../common/audio_history.h"
#include <algorithm>
#include <cstring>
#include <vector>
#include <mutex>
#include <avisynth.h>
#ifdef _WIN32
#include <avs/win.h> // MultiByteToWideChar, _wfopen: utf8 file name
#endif



enum {N_BANDS=18};

struct eq_config
{
	int bands[N_BANDS];
};

static const eq_config def_bands = {20,20,20,20,20,20,20,20,20,20,20,20,20,20,20,20,20,20};


static void setup_bands(const eq_config & src,double dst[N_BANDS])
{
	int n;
	for(n=0;n<N_BANDS;n++)
	{
		dst[n] = (double)pow(10.0,(src.bands[n]-20)/-20.0);
	}
}


// SuperEQ is a streaming FIR filter: it continues from where the previous request ended.
// - A request behind the current position, within the last 4 seconds, is copied from the output history.
// - A request ahead by less than 10 seconds is filtered through the gap.
// - Otherwise it restarts two filter blocks before the request, on the block grid of a sequential read
//   (multiples of winlen from 0), so the samples are the same as from a sequential read.
class AVSsupereq : public GenericVideoFilter
{
private:
  std::mutex audio_mutex;
  std::vector<supereq_base*> eqs;
  paramlist paramroot;
  eq_config my_eq;
  double band_gains[N_BANDS];

  int nch;
  int srate;
  int64_t winlen = 1;

  std::vector<SFLOAT> inbuf;    // one second of input, interleaved
  std::vector<SFLOAT> passbuf;  // one channel of it
  std::vector<SFLOAT> outq;     // filtered output not yet delivered, interleaved
  int64_t outq_head = 0;        // frames already taken from outq
  int64_t outq_frames = 0;

  int64_t next_sample = 0;      // stream position of the next output frame (= outq_head)
  int64_t inputReadOffset = 0;  // next input frame to feed
  bool force_restart = true;    // first request starts the filters
  AudioHistory hist;

  void Init()
  {
    nch = vi.AudioChannels();
    srate = vi.audio_samples_per_second;
    setup_bands(my_eq, band_gains);
    inbuf.resize((size_t)srate * nch);
    passbuf.resize((size_t)srate);
    hist.Init((int64_t)srate * 4, nch);
    supereq<float> probe;
    winlen = probe.get_winlen();
  }

  void Restart(int64_t start)
  {
    for (auto e : eqs)
      delete e;
    eqs.clear();
    for (int n = 0; n < nch; n++) {
      eqs.push_back(new supereq<float>);
      eqs[n]->equ_makeTable(band_gains, &paramroot, (double)srate);
    }
    // two blocks before the block of 'start': the output from there on has the full filter history
    const int64_t block = start >= 0 ? start / winlen : -((winlen - 1 - start) / winlen); // floor
    const int64_t s0 = (block - 2) * winlen;
    inputReadOffset = s0;
    next_sample = s0;
    outq_head = outq_frames = 0;
    hist.Reset(s0, s0 + 2 * winlen); // the warm-up blocks are not stored
    force_restart = false;
  }

  // filter one more second of input into outq
  void Refill(IScriptEnvironment* env)
  {
    child->GetAudio(inbuf.data(), inputReadOffset, srate, env);
    inputReadOffset += srate;
    int samples_out = 0;
    for (int n = 0; n < nch; n++) {
      for (int s = 0; s < srate; s++)
        passbuf[s] = inbuf[(size_t)s * nch + n];
      eqs[n]->write_samples(passbuf.data(), srate);
    }
    for (int n = 0; n < nch; n++) {
      int got = 0;
      const SFLOAT* data_out = eqs[n]->get_output(&got);
      if (n == 0) {
        samples_out = got;
        outq.resize((size_t)samples_out * nch);
      }
      // every channel has the same block structure, so the same count
      const int m = std::min(got, samples_out);
      for (int s = 0; s < m; s++)
        outq[(size_t)s * nch + n] = data_out[s];
    }
    outq_head = 0;
    outq_frames = samples_out;
  }

  // deliver 'frames' output frames from next_sample on (dst == nullptr: discard), keep them in the history
  void Produce(SFLOAT* dst, int64_t frames, IScriptEnvironment* env)
  {
    while (frames > 0) {
      if (outq_head == outq_frames)
        Refill(env);
      const int64_t n = std::min(frames, outq_frames - outq_head);
      const SFLOAT* src = &outq[(size_t)(outq_head * nch)];
      if (dst) {
        memcpy(dst, src, (size_t)(n * nch) * sizeof(SFLOAT));
        dst += n * nch;
      }
      hist.Append(src, n);
      outq_head += n;
      next_sample += n;
      frames -= n;
    }
  }

  void GetAudioPiece(SFLOAT* out, int64_t start, int64_t count, IScriptEnvironment* env)
  {
    // behind the current position, but inside the output history: copy, no restart
    if (!force_restart && start < next_sample && hist.Has(start)) {
      const int64_t n = std::min(count, next_sample - start);
      hist.Read(out, start, n);
      if (n == count)
        return;
      out += n * nch; // the rest continues from next_sample
      start += n;
      count -= n;
    }
    if (force_restart || start < next_sample || start > next_sample + (int64_t)srate * 10)
      Restart(start);
    if (next_sample < start)
      Produce(nullptr, start - next_sample, env); // skip: filter through the gap
    Produce(out, count, env);
  }

public:
AVSsupereq(PClip _child, const char* filename, bool utf8, IScriptEnvironment* env)
: GenericVideoFilter(_child)
{
  my_eq = def_bands; // bands missing from the file: 0 dB

  FILE *settingsfile;
#ifdef _WIN32
  if (utf8) { // file name in UTF-8
    const int n = MultiByteToWideChar(CP_UTF8, 0, filename, -1, NULL, 0);
    std::vector<wchar_t> w(n > 0 ? n : 1, L'\0');
    if (n > 0)
      MultiByteToWideChar(CP_UTF8, 0, filename, -1, w.data(), n);
    settingsfile = _wfopen(w.data(), L"r");
  }
  else
#else
  (void)utf8;
#endif
  settingsfile = fopen(filename, "r");

  if (settingsfile != NULL) {
    int n;
    for(n=0;n<N_BANDS;n++) {
      int readval;
      if (fscanf(settingsfile, "%d", &readval) == 1) {
        my_eq.bands[n] = ((-readval)+20);
      }
    }
    fclose(settingsfile);
  } else {
    env->ThrowError("SuperEQ: Could not open file");
  }
  Init();
}

AVSsupereq(PClip _child, int* values, IScriptEnvironment* env)
: GenericVideoFilter(_child)
{
  for (int n = 0; n < N_BANDS; n++)
    my_eq.bands[n] = (-values[n] + 20);
  Init();
}

// The filters keep their state between calls: one instance, one GetAudio at a time (audio_mutex).
// GetAudio is called from Prefetch threads too when a filter requests audio in GetFrame; the output
// history serves the readers that are behind, without a restart. Not MT_SERIALIZED: that locks
// GetFrame too, the video before SuperEQ would run on one thread at a time under Prefetch.
int __stdcall SetCacheHints(int cachehints, int frame_range) override
{
  return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
}

void __stdcall GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) override
{
  std::lock_guard<std::mutex> lock(audio_mutex); // the state below: one call at a time; video is not locked
  // pieces of at most one second: the filter counts samples in int
  SFLOAT* out = (SFLOAT*)buf;
  try {
    while (count > 0) {
      const int64_t n = std::min(count, (int64_t)srate);
      GetAudioPiece(out, start, n, env);
      out += n * nch;
      start += n;
      count -= n;
    }
  }
  catch (...) {
    // a child error can leave the filters half fed: restart on the next request
    force_restart = true;
    hist.Reset(next_sample, next_sample);
    throw;
  }
}

~AVSsupereq()
{
  for (auto e : eqs)
    delete e;
}

};

AVSValue __cdecl Create_SuperEq(AVSValue args, void*, IScriptEnvironment* env) {

  PClip clip = args[0].AsClip();

  if (!clip->GetVideoInfo().HasAudio())
    env->ThrowError("Input clip does not have audio.");

  if (!(clip->GetVideoInfo().SampleType()&SAMPLE_FLOAT))
    env->ThrowError("Input audio sample format to SuperEQ must be float.");

  return new AVSsupereq(args[0].AsClip(), args[1].AsString(), args[2].AsBool(false), env);
}

AVSValue __cdecl Create_SuperEqCustom(AVSValue args, void*, IScriptEnvironment* env) {

  PClip clip = args[0].AsClip();

  if (!clip->GetVideoInfo().HasAudio())
    env->ThrowError("Input clip does not have audio.");

  if (!(clip->GetVideoInfo().SampleType()&SAMPLE_FLOAT))
    env->ThrowError("Input audio sample format to SuperEQ must be float.");

  int eq[N_BANDS];
  AVSValue args_c = args[1];
  const int num_args = args_c.ArraySize();
  for (int i = 0; i<N_BANDS; i++) {
    eq[i] = i<num_args ? args_c[i].AsInt() : 0;
  }
  return new AVSsupereq(args[0].AsClip(), eq, env);
}
