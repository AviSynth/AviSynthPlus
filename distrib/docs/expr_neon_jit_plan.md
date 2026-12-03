# Expr: NEON (AArch64) JIT, plan

Status 2026-11-30: phases 1 and 2 done (emitter `avs_core/filters/exprfilter/a64emit.h`, test
`helper/expr_jit_check/a64enc_test`). Next: phase 3, generator core. Arm XML and AAPCS64:
`C:vsplus_build_depsrm_docs`.

## Why

On aarch64 Expr runs the vector C interpreter (`optVectorC`, 16 floats per operator dispatch). Measured on x86
(i7-11700, 1920x1080, ms per frame), the 4-wide SSE JIT against the same interpreter built with clang-cl (Clang 22.1.3)
and with MSVC:

| Expression | SSE JIT | vector C, clang-cl | vector C, MSVC | JIT advantage |
|---|---|---|---|---|
| `x y + 2 /` | 0.93-1.35 | 7.4 | 7.9-8.0 | 5.5-8x |
| compares, and/or, `?:` | 2.5-3.3 | 16.7-18.1 | 16.6-17.6 | 5.5-7x |
| pow/exp/log/tan | 24-26 | 65-67 | 65-69 | 2.5-2.8x |
| 5x5 box `:c` | 5.8-8.3 | 213-240 | 216-219 | 26-41x |
| Sobel `:m` | 4.4-5.0 | 160-173 | 109-123 | 35-37x |

The compiler does not matter (clang-cl is no faster): the interpreter's cost is structural (operator dispatch, memory
round trip per operator, relative pixels one at a time). A NEON JIT is expected to give a similar gain on aarch64;
to be confirmed on the RPi 5.

## Decisions (2026-11-30)

- Targets: Linux aarch64 and Windows ARM64 (llvm-mingw cross build). macOS: implemented 2026-11-30, not tested
  (`a64platform.h`: `MAP_JIT` region, `pthread_jit_write_protect_np` around the copy, `sys_icache_invalidate`;
  without the host's allow-jit entitlement under the hardened runtime mmap fails and the C path is used).
  Compiled by the CI macOS arm64 job; a run needs a Mac (expr_cmp builds there like on Linux).
- Reference output: the aarch64 C path. Exact for arithmetic, compares, `?:`, rounding, loads/stores, relative pixels
  and border modes; within tolerance for exp/log/pow/sin/cos/tan/atan2 (C uses libm, the JIT the Cephes polynomials,
  as on x86 today). Integer formats: equal to C, as on x86.
- No FMA fusing: the C path computes every operator separately, so `fmla`/`fmls` only inside the math functions.
- Own A64 emitter. No code copied from external tools (asmjit, xbyak_aarch64, LLVM...). Encodings from Arm's A64 ISA
  documentation; llvm-mingw's clang assembler + llvm-objdump only as a black-box reference to check our bytes.
- jitasm stays for x86/x64 (works, checked by the corpus and evex_test). It cannot be extended to A64 sensibly.

## Architecture

### What is reused

- As is: parser and optimizer (ExprOp list), `processFrame` row setup and the generated code's interface
  (`proc(rwptrs, ptroffsets, niter, y)`), the right-aligned last group, border mode rules, the constant table and the
  Cephes polynomials, the corpus.
- As template: `ExprEvalAvx2` (the AVX2 generator). VEX is three-operand like A64, nearly line by line
  (`vaddps d,a,b` -> `fadd d.4s,a.4s,b.4s`). The vector mask idiom maps directly (`fcmgt` etc. give all ones / zero),
  `bsl`/`bit`/`bif` replace `vblendvps`.

### Emitter (new, ours)

- Fixed 32-bit instruction words: one small function per instruction form, writing the documented fields.
- About 80 forms: FP arithmetic (fadd, fsub, fmul, fdiv, fsqrt, fmin/fmax, fminnm/fmaxnm, fabs, fneg, fmla/fmls),
  compares (fcmeq/fcmgt/fcmge, register and zero forms), logic (and, orr, eor, bic, bsl/bit/bif, not), integer
  (add, sub, shl, ushr, sshr), conversions (scvtf, ucvtf, fcvtzs, fcvtzu, frintn/m/p/z/a, fcvtl/fcvtn for half),
  widening/narrowing (uxtl/ushll, xtn, sqxtun, uqxtn), moves (mov/orr, dup, movi), loads/stores (ldr/str q/d/s with
  immediate and register offsets, ld1/st1, ldp/stp), general purpose (add/sub/mov/madd, csel, cmp, b/b.cond/cbz,
  ret), prolog/epilog (stp/ldp with pre/post index).
- Labels and branch fixups (b, b.cond, cbz/cbnz: imm19/imm26 offsets).

### Registers: no allocator (first version)

- 32 V registers, 4 floats each. Stack depth maps to fixed registers: single lane depth i -> v(i), dual lane depth i ->
  pair. Math function temporaries and constants (zero, one, masks) at the top registers.
- Expressions deeper than the register budget: first version falls back to the C path for that plane (rare; to be
  counted on the corpus and on the Dogway set). A spill area only if the count says it is needed.
- `dup`, `swap` and variable loads become register moves.

### Platform layer

- The RPi 5 kernel uses 16 KB pages: take the page size from the system, never assume 4 KB.
- Executable memory: Windows VirtualAlloc + VirtualProtect, Linux mmap + mprotect (W^X: write, then switch to
  read+execute).
- Instruction cache: `FlushInstructionCache` (Windows), `__builtin___clear_cache` (Linux). Mandatory on ARM.
- ABI: AAPCS64. Callee-saved x19-x28 and the low 64 bits of v8-v15 (save only what is used). x18 is reserved on
  Windows (and macOS): never used.

### Semantics to match the C path

- min/max: C `std::min/max` style vs A64 `fmin` (NaN propagating) / `fminnm` (number wins): choose per operator to
  equal the C reference, compare + `bsl` where neither matches.
- float -> int: `fcvtzs` saturates, x86 gives 0x80000000; stores clamp first, internal uses to be checked.
- Rounding: `frintn` (to nearest even) / `frinta` (half away) as the C reference does for each operator.
- 8/16 bit loads: two-step widening; stores: saturating narrowing in two steps.

## Phases

1. DONE. 10952 instructions byte identical with llvm-mingw's assembler and GNU as (on the Pi). Not yet in the
   emitter: vector `fmov` immediate, `ld1`/`st1` multiple structures, `tbl`; add when the generator needs them.
   Emitter + encoder test (Windows only): a generator writes every form used as emitter calls and as assembly text;
   `aarch64-w64-mingw32-clang -c` + `llvm-objdump -d` give the reference bytes; compare (as evex_test).
2. DONE (`a64platform.h`, test `helper/expr_jit_check/a64run_test`): RPi 5 (GCC 14, Clang 19) and qemu pass,
   Windows ARM64 compiles (not run). Code memory is written, then switched to read+execute; the system rounds to the
   page size. GP registers x0..x17 are enough without saving; d8..d15 saved on request.
   Platform layer: executable memory, cache flush, prolog/epilog; a trivial generated function run on the RPi and under
   qemu (WSL).
3. IN PROGRESS. Step 1 done (2026-11-30): `aarch64/expr_jit_neon.cpp`, 8 bit in/out, + - * / max min sqrt abs,
   constants, sx/sy, dup/swap, up to all inputs, LUT mode, right-aligned tail; 30 stack registers, retry with one
   lane; other operations: C path per plane. `optSSE2=false` turns the AArch64 JIT off. Test and timing:
   `helper/expr_jit_check/a64expr_test` (6885 cases equal to C on the RPi 5). RPi 5, 1080p Y8, ms per frame,
   C / JIT 1 lane / 2 lanes: `x y + 2 /` 11.8/3.95/3.36; 4 input mixed with sqrt 40.9/8.68/7.54.
   Steps 2 and 3 done (2026-11-30): 10..16 bit and float in/out (mixed inputs, other output format, scale_inputs,
   clamp_float), compares, and/or/xor/not, ?:, clip, sgn, neg, round/floor/ceil/trunc, variables, frameno/time/
   width/height, frame properties. 22924 comparisons equal to C; three deliberate breakages are all caught.
   1080p ms per frame C / JIT 2 lanes: ternary Y8 21.5/4.32, variables 44.2/5.45, Y32 ternary 20.5/2.81.
   Step 4 done (2026-11-30): relative pixels, all border modes, any distance (borderIndex formula in the
   generated code, no C fallback for far offsets), :k filler with scale_inputs conversion. 27962 comparisons equal;
   five deliberate breakages caught. 1080p ms per frame C / NEON: 4 neighbours Y8 51.7/4.50, Sobel :m 78.5/6.03,
   5x5 box Y8 286/32.4, Y32 253/24.1 (25 deep stack: one lane only).
   Phase 4 done (2026-11-30): exp, log, pow, sin, cos, tan, atan2, fmod, ported from the AVX2 code.
   `expr_cmp hash` (Windows build against the MinGW AviSynth.dll, AVX2) and the Pi give the same 1196
   hashes; `expr_cmp probe` prints a special value grid (found three pow deviations: 0^p zeroed for p<0
   instead of p>0, fcvtzs saturation at p=2^31, ordered p!=0). 34166 comparisons with C pass (tolerance
   3.3e-5). Found on the way: C path stack overflow with "pow 3" (fixed separately, changelog).
   1080p Y8 ms C / JIT 1 lane / 2 lanes: pow 37.3/33.6/29.9, exp+log 38.0/22.0/18.3, sin+cos 66.0/15.6/12.6,
   atan2 62.5/11.9/9.8, fmod 26.7/6.6/5.0.
   pow then tuned: special cases skipped when all bases are positive, as x86 (xtn+xtn+fmov+cbz):
   29.9 -> 26.4; three passes over the lanes (log, exp, special cases) instead of the whole pow per
   lane, so the lanes' chains overlap: -> 21.1 ("log 2.2 * exp" 19.3). Same bits as before.
   Phase 5 (2026-11-30): the x86 script set (55 scripts, 1080p: ExTools via the Dogway functions, box5/sobel
   in every border mode, k set) on the RPi 5, `a64expr_test/scripts.sh` (script_bench, core 3, no throttling).
   Every plane got NEON code, all with two lanes: no C fallback (counted with the `neon-cpath` dump line).
   ms per frame C / NEON: box5 Y8 268-335 / 17.4-21.7 (12-19x), Y32 244-312 / 10.4-13.4 (18-29x); sobel Y8
   154-188 / 11.1-13.4 (11-17x), Y32 142-177 / 6.5-8.0 (18-27x); ex_bilateral ~990 / 73-83 (12-14x), ex_kirsch
   376-383 / 16.5-19.4 (19-23x), ex_median 260-270 / 11.6-16.9 (16-22x), ex_boxblur/expand/smooth/sobel
   108-141 / 5.8-11.1 (12-22x); k set (simple per pixel) 4-9x, k_math (pow, exp, log, tan) 2.7-2.8x.
   Pattern: 8/16 bit kernels take 1.4-1.7x the float time (x86: 1.3-1.4x): the per load widening of the
   relative loads; the first tuning candidate, with one inside-the-row test per group.
   Tuning (2026-11-30): one inside-the-row test per group for all relative loads (min/max dx), the body
   generated twice (no per load test and border code in the fast one). Float kernels 1.12-1.22x faster
   (box5 Y32 10.4 -> 8.6, sobel Y32 6.5 -> 5.4), 8/16 bit 1.01-1.04x, ExTools unchanged.
   8 bit is bound by the per load widening, not the scalar work. C intrinsics microbenchmark on the Pi
   (box5 kernel, 25 loads of 8 pixels, clang/gcc -O2): uxtl+uxtl+uxtl2+ucvtf 13.9 ms, zip with zero 13.8,
   two tbl 13.0, tbl + orr 0x4B000000 + fsub 2^23 12.7-12.9, float source 5.8-6.3; widening each source row
   once (16 pixels) and the dx positions by ext 10.1 (1.38x).
   Shared source rows (done, 2026-11-30; emitter: `ext`, 16 byte form, checked against the assembler).
   The trick: a kernel reads one source row at several dx (a 5x5 box: each row 5 times), and every load
   widened its pixels to float again. Now, in the inside-the-row body, each 8/16 bit row with two or
   more loads is loaded and converted once per group, into nv float vectors covering all its dx plus the
   group width (x + lo .. x + lo + 4*nv - 1); a load at dx becomes per lane one `ext` of two neighbouring
   vectors (k = 4*lane + dx - lo: vectors k/4, k/4+1, shift k%4 elements) or a `mov`. scale_inputs and
   the :k row filler are applied once to the row. The window is extended to the left so that it ends at
   the last pixel needed (no read past it: last row, pitch == width); the group's inside test covers it.
   Rows are keyed by (clip, dy, border, load type, conversion, filler) and get registers after the stack
   and the math scratch, before the cached constants; rows that do not fit load as before.
   Details: the comment at `HoistedRow` in `aarch64/expr_jit_neon.cpp`.
   1080p ms per frame, before -> after (C): box5 Y8 16.8-21.3 -> 11.7-12.7 (268-335), Sobel Y8 11.0-13.2
   -> 8.6-9.1 (154-188), ex_sobel Y8/Y16 1.18-1.20x, ex_median/kirsch/boxblur/smooth 8/16 bit 1.05-1.10x,
   float unchanged. 8 bit kernels now 17-28x the C path. Tests: new same-row cases (:k rows, scale_inputs
   int/allf); deliberate breakages of the ext choice, the row filler and the conversion are caught.
   Possible on x86 too (vpalignr / valignd on converted rows), not tried.
   Not done: tbl widening (+7% in the microbenchmark).
   Tuning candidates (kernels gain 9-14x, x86 JIT gained 25-40x): one inside-the-row test per group instead of
   one per load, source row pointers and xcounter in registers, 4 lanes, spill for deep stacks.
   Tuning later: 4 lanes, pointers kept in registers.
   Generator core: loads/stores of every format, arithmetic, compares, `?:`, logic, variables, frame properties,
   spatial x/y, the right-aligned tail, relative pixels in every border mode. Corpus against the C path.
4. Math functions (exp, log, pow, sin, cos, tan, atan2, fmod), ported from the AVX2 versions; corpus with the
   tolerance rule.
5. Benchmarks on the RPi 5: JIT vs vector C, the x86 script set (kb/s2: ExTools, border modes, k set).
6. Windows ARM64 build check (llvm-mingw), docs, changelog.

## Test workflow

- Encoder (phase 1): Windows, llvm-mingw at `C:\avsplus_build_deps\llvm-mingw-*` (clang for aarch64 + llvm-objdump).
- Quick runs: WSL aarch64 cross build + qemu (`helper/aarch64_test`).
- Correctness and speed: the RPi 5 (Raspberry Pi OS trixie), see `helper/rpi_remote_bench.md`. Access through the
  local `ssh rpi5` alias (host, port and key in `~/.ssh/config` on the Windows machine, not in the repository):
  key-only login, unprivileged `avsbench` user, `BatchMode yes`.
  - Native build on the Pi (GCC and Clang), `corpus.py` with Linux library loading (`libavisynth.so`; modes: NEON
    dual/single, C path).
  - Benchmarks: C-API `bench` tool built on the Pi, `taskset -c 3`, `performance` governor, active cooler,
    `vcgencmd get_throttled` = 0x0 before and after.

## Documentation to download (by the user)

| What | Where | For |
|---|---|---|
| A64 ISA XML (`ISA_A64_xml_A_profile-*.tar.gz`) | developer.arm.com, Exploration Tools | instruction encodings |
| AAPCS64 (`aapcs64.pdf`) | github.com/ARM-software/abi-aa | calling convention |
| Overview of ARM64 ABI conventions | learn.microsoft.com | Windows ARM64 (x18, stack) |
| Cortex-A76 Software Optimization Guide | developer.arm.com | latencies/ports (RPi 5) |
| optional: Neoverse N1/V1 SOG | developer.arm.com | other cores |
| later: Porting JIT compilers to Apple silicon | developer.apple.com | macOS |

## Open questions

- Dual lane default on NEON (32 registers: likely, as zmm), to be measured.
- Register budget vs real expressions: count planes that would fall back (corpus, ExTools set).
- RPi 5 access via the port forward: Tailscale later (same `rpi5` alias).

## `opt` parameter (decided 2026-11-30, separate change after the JIT)

- New `Expr` int parameter `opt`, numbering as in MaskTools: 0 auto, 1 C, 2 SSE2, 3 SSE4.1, 4 AVX, 5 AVX2;
  proposed 6 AVX-512 base, 7 AVX-512 fast (to confirm). AArch64: 1 C, any other value NEON.
- `optAvx2` and `optSSE2` (debug parameters) can be removed: checked in `D:\UniversalPluginsFolders` (1131 script
  files): never named, no positional use (a positional value only gets through after `Undefined()`).
- `optSingleMode` (420 uses there) and `optVectorC` stay.
