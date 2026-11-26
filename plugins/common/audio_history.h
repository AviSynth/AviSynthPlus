// AviSynth+  Copyright 2026- AviSynth+ Project
// SPDX-License-Identifier: GPL-2.0-or-later WITH AdditionRef-AviSynth-exception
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

// Avisynth+ audio plugins (Shibatch, TimeStretch): output history of a streaming audio filter.
//
// A streaming filter (SSRC, SuperEQ, TimeStretch) continues from where the previous request ended. When two readers
// are at different positions (the host reading the audio while a filter requests it in GetFrame under
// Prefetch), the one that is behind is served from the last few seconds of output, without a restart.

#ifndef __AVSPLUGINS_AUDIO_HISTORY_H__
#define __AVSPLUGINS_AUDIO_HISTORY_H__

#include <avisynth.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

class AudioHistory
{
  // ring buffer of 'cap' sample frames; valid stream positions: [end - len, end)
  std::vector<SFLOAT> buf;
  int64_t cap = 0;
  int nch = 0;
  int64_t end = 0;
  int64_t len = 0;
  int64_t warm = 0; // frames before this position are not stored (warm-up of a restarted filter)

  int64_t Index(int64_t pos) const { return ((pos % cap) + cap) % cap; }

public:
  void Init(int64_t cap_frames, int channels)
  {
    cap = cap_frames;
    nch = channels;
    buf.assign((size_t)(cap * nch), 0.0f);
  }

  // the next appended frame is at 'pos'; frames before 'warm_pos' are dropped
  void Reset(int64_t pos, int64_t warm_pos)
  {
    end = pos;
    len = 0;
    warm = warm_pos;
  }

  bool Has(int64_t pos) const { return pos >= end - len && pos < end; }

  void Append(const SFLOAT* src, int64_t frames)
  {
    if (end < warm) {
      const int64_t drop = std::min(frames, warm - end);
      src += drop * nch;
      frames -= drop;
      end += drop;
    }
    if (frames <= 0)
      return;
    if (frames > cap) { // only the last 'cap' frames are kept
      src += (frames - cap) * nch;
      end += frames - cap;
      frames = cap;
    }
    int64_t pos = end;
    int64_t left = frames;
    while (left > 0) {
      const int64_t idx = Index(pos);
      const int64_t n = std::min(left, cap - idx);
      memcpy(&buf[(size_t)(idx * nch)], src, (size_t)(n * nch) * sizeof(SFLOAT));
      src += n * nch;
      pos += n;
      left -= n;
    }
    end += frames;
    len = std::min(len + frames, cap);
  }

  // [pos, pos + frames) must be inside the valid range
  void Read(SFLOAT* dst, int64_t pos, int64_t frames) const
  {
    while (frames > 0) {
      const int64_t idx = Index(pos);
      const int64_t n = std::min(frames, cap - idx);
      memcpy(dst, &buf[(size_t)(idx * nch)], (size_t)(n * nch) * sizeof(SFLOAT));
      dst += n * nch;
      pos += n;
      frames -= n;
    }
  }
};

#endif // __AVSPLUGINS_AUDIO_HISTORY_H__
