// AviSynth+.  Copyright 2026 AviSynth+ Project
// https://avs-plus.net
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

#ifndef AVS_THREADCALLSTATE_H
#define AVS_THREADCALLSTATE_H

// The call stack state of the calling OS thread:
// - FrameDepth: how deep it is in GetFrame (an Invoke made inside a GetFrame is a runtime one: no caches, no MT guards),
// - InvokeDepth: how deep it is in Invoke (Prefetch and the device transfer filters do not submit jobs then),
// - SuppressCaching: the caches below must not grow for the frame being made (LruCache, CacheStack),
// - ScriptUtf8: the running call comes from a UTF-8 script (Invoke_).
//
// Kept per OS thread for every thread, not in ScriptEnvironmentTLS: threads not started by AviSynth (a host's
// GUI, frame and clip threads) have no ScriptEnvironmentTLS of their own and share the core's. There one thread's
// state leaked into a GetFrame or Invoke running at the same time on another thread, e.g. AvsPmod building a new
// clip while its frame thread was still in GetFrame: the Invoke counted as made inside a GetFrame, and every
// filter of the new clip got no cache.
//
// History (Nekopanda, AviSynth Neo, backported to AviSynth+):
// - 2018-03 "Fix deadlock of ScriptClip on MT": GetFrame and Invoke depth became __declspec(thread) counters.
//   An Invoke made inside a GetFrame (ScriptClip under MT) must not take the environment lock: another
//   thread may hold it inside its own Invoke while waiting for this thread's frame, a long standing deadlock.
//   Inside an Invoke, Prefetch must not hand GetFrame(0) of a constructor to worker threads for the same reason.
//   Both answer "is THIS thread inside GetFrame / Invoke", so the counters were per OS thread.
// - 2018-07 "Add ThreadScriptEnvironment" / "Move thread local variables to ScriptEnvironmentTLS": the counters
//   moved into the per-environment TLS block, to tie the state to an environment (several environments in one
//   process). This assumed one host thread per environment: worker threads got their own block, host threads use
//   the core's one. AvsPmod breaks that assumption, it uses one environment from two host threads (GUI and frame
//   thread), so their counters became shared, see above.
// Now per OS thread again, as in the 2018-03 design. The deadlock protection is the same: a thread's own depth
// still decides for its own Invoke and Prefetch, the cross-thread case is covered by invoke_mutex (3.7.2).
// Two environments on one thread share the state too, as they always did on a Prefetch worker thread (g_TLS
// wins over any environment's own block). Example: AviSource("x.avs") opens a second environment. Built at load
// time it only sees InvokeDepth (its Prefetch runs serially for the constructors' frames); built inside a
// GetFrame (in ScriptClip) its filters get no caches, slower, same output.
//
// Four thread local values, no allocation, stored like g_TLS: TlsGetValue on XP_TLS builds (implicit TLS fails
// in a DLL loaded by LoadLibrary on XP), implicit TLS otherwise. See avisynth.cpp.
namespace ThreadCallState {
  int FrameDepth();
  void SetFrameDepth(int depth);
  int InvokeDepth();
  void SetInvokeDepth(int depth);
  bool SuppressCaching();
  void SetSuppressCaching(bool on);
  bool ScriptUtf8();
  void SetScriptUtf8(bool on);

  // one GetFrame level for its lifetime
  class ScopedFrameLevel {
  public:
    ScopedFrameLevel() { SetFrameDepth(FrameDepth() + 1); }
    ~ScopedFrameLevel() { SetFrameDepth(FrameDepth() - 1); }
    ScopedFrameLevel(const ScopedFrameLevel&) = delete;
    ScopedFrameLevel& operator=(const ScopedFrameLevel&) = delete;
  };

  // one Invoke level for its lifetime
  class ScopedInvokeLevel {
  public:
    ScopedInvokeLevel() { SetInvokeDepth(InvokeDepth() + 1); }
    ~ScopedInvokeLevel() { SetInvokeDepth(InvokeDepth() - 1); }
    ScopedInvokeLevel(const ScopedInvokeLevel&) = delete;
    ScopedInvokeLevel& operator=(const ScopedInvokeLevel&) = delete;
  };
}

#endif // AVS_THREADCALLSTATE_H
