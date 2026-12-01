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

// AArch64 Expr JIT: what depends on the operating system and the calling
// convention (executable memory, instruction cache, function entry and exit).
//
// The generated function is a leaf with the signature
//   void proc(void* rwptrs, intptr_t ptroffsets[], intptr_t niter, uint32_t spatialY);
// x0..x3 hold the parameters. Free to use without saving: x0..x17, v0..v7,
// v16..v31. Never use x18: reserved on Windows and macOS. x19..x28 would need
// saving, the generator does not use them. Of v8..v15 the low 64 bits are
// preserved by prologue / epilogue when asked for.
//
// No unwind data is registered: the generated code calls nothing and must not
// raise exceptions.

#ifndef AVS_EXPR_A64PLATFORM_H
#define AVS_EXPR_A64PLATFORM_H

#include <cstddef>
#include <cstring>

#include "a64emit.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#if defined(__APPLE__)
#include <libkern/OSCacheControl.h> // sys_icache_invalidate
#include <pthread.h>                // pthread_jit_write_protect_np
#endif

namespace a64 {

// save_fp: the code uses any of v8..v15
inline void prologue(Emitter& e, bool save_fp) {
  if (!save_fp)
    return;
  e.sub(sp, sp, 64); // sp stays 16 byte aligned
  for (int i = 0; i < 8; i++)
    e.str(D64, V{ 8 + i }, sp, 8 * i);
}

// restores and returns
inline void epilogue(Emitter& e, bool save_fp) {
  if (save_fp) {
    for (int i = 0; i < 8; i++)
      e.ldr(D64, V{ 8 + i }, sp, 8 * i);
    e.add(sp, sp, 64);
  }
  e.ret();
}

inline void freeExecutable(void* p, size_t bytes) {
  if (!p)
    return;
#if defined(_WIN32)
  (void)bytes;
  VirtualFree(p, 0, MEM_RELEASE);
#else
  munmap(p, bytes);
#endif
}

// A copy of the code in memory that can be executed, never writable and
// executable at the same time (macOS: not for the writing thread). nullptr:
// not possible (the caller falls back to the C path). Release with
// freeExecutable and the same byte count.
// The system rounds the size to its page size (16 KB on a Raspberry Pi 5).
inline void* makeExecutable(const void* code, size_t bytes) {
  if (bytes == 0)
    return nullptr;
#if defined(__APPLE__)
  // Apple silicon ("Porting just-in-time compilers to Apple silicon", developer.apple.com):
  // runtime code only in a MAP_JIT region, which is RWX to the kernel; writing is switched on
  // and off per thread with pthread_jit_write_protect_np. Under the hardened runtime the host
  // needs the com.apple.security.cs.allow-jit entitlement, else mmap fails: C path.
  // macOS on arm64 is 11.0 or later: the functions are always there.
  // Tested on GitHub's macOS 15 runners (Apple silicon): JIT == C.
  if (!pthread_jit_write_protect_supported_np())
    return nullptr;
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_ANON | MAP_PRIVATE | MAP_JIT, -1, 0);
  if (p == MAP_FAILED)
    return nullptr;
  pthread_jit_write_protect_np(0); // this thread: writable, not executable
  std::memcpy(p, code, bytes);
  pthread_jit_write_protect_np(1); // this thread: executable, not writable
  sys_icache_invalidate(p, bytes);
  return p;
#elif defined(_WIN32)
  void* p = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (!p)
    return nullptr;
  std::memcpy(p, code, bytes);
  DWORD old_protect;
  if (!VirtualProtect(p, bytes, PAGE_EXECUTE_READ, &old_protect)) {
    freeExecutable(p, bytes);
    return nullptr;
  }
  FlushInstructionCache(GetCurrentProcess(), p, bytes);
  return p;
#else
  // fd must be -1 for MAP_ANON
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (p == MAP_FAILED)
    return nullptr;
  std::memcpy(p, code, bytes);
  // the data and instruction caches are not coherent on ARM
  __builtin___clear_cache(static_cast<char*>(p), static_cast<char*>(p) + bytes);
  if (mprotect(p, bytes, PROT_READ | PROT_EXEC) != 0) {
    freeExecutable(p, bytes);
    return nullptr;
  }
  return p;
#endif
}

} // namespace a64

#endif // AVS_EXPR_A64PLATFORM_H
