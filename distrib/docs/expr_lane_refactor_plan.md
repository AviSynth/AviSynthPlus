# Expr JIT: lane groups instead of single/dual copies (plan, 2026-11-29)

## Now

- Two JIT generators in `avs_core/filters/exprfilter/exprfilter.cpp`: `ExprEval` (SSE, ~1050 lines,
  `processingLoop` from ~1909) and `ExprEvalAvx2` (~1330 lines, from ~3002).
- Each has a `processSingle` branch in nearly every op (~100): `stack` (pair of registers, dual) and `stack1`
  (one register). With SSE/AVX2 most ops exist 4 times.
- The single path is not only `optSingleMode`: `main()` uses it for the row tail too
  (`processingLoop<true, …>` when <= 4 (AVX2: 8) pixels are left; `<…, true>` = masked partial group).
- ~80% of the ops are the same instruction per register (`EXP_PS(t1.first); EXP_PS(t1.second);`).
  Lane specific: spatial X (`spatialX`/`spatialX2`), 8/16 bit loads (dual: one wide load + unpack lo/hi),
  masking (last register only, `doMask`), relative loads (`relLoad4` vs `relLoad8` with its 8 pixel fast
  path), stores (dual packs both registers).
- The only absolute address in the code: the constant table pointer (`logexpconst`, `logexpconst_avx`).
- jitasm: no zmm/EVEX, 16 physical vector registers.

## Phase 0: safety net (before any change)

- JIT dump in a test build (`AVS_EXPR_JIT_DUMP` define; env var `AVS_EXPR_JIT_DUMP` = output file): per
  plane the code bytes (`GetCode()`/`GetCodeSize()`), with the constant table address blanked.
- Corpus: every op, all input/output bit depths (8/10/16/32), widths 1..40 (every tail case), relative
  loads in all border modes with dx/dy at the limits, deep stacks (spills). For SSE, AVX2, single and dual.
- Recorded: JIT bytes per case and output hashes, also of the C path.
- Phases 1-3 must give byte-identical JIT code.

## Phase 1: lane groups in `ExprEval` (SSE)

```cpp
template<class R, int L> struct Lanes { R r[L]; };       // R = XmmReg, L = 1, 2
std::vector<Lanes<XmmReg, L>> stack;                      // replaces stack + stack1
template<class F> void unary(F f)  { auto& t = stack.back(); for (auto& r : t.r) f(r); }
template<class F> void binary(F f) { auto b = pop(); auto& a = stack.back();
                                     for (int i = 0; i < L; ++i) f(a.r[i], b.r[i]); }
// ternary(), splat(r0): broadcast lane 0 to all lanes (movaps)
else if (iter.op == opExp) unary([&](XmmReg& x) { EXP_PS(x) });
else if (iter.op == opAdd) binary([&](XmmReg& a, XmmReg& b) { addps(a, b); });
```

- `processingLoop<bool single, bool mask>` -> `processingLoop<int L, bool mask>`.
- `OneArgOp`/`TwoArgOp`/`CmpOp`/`LogicOp` and their `_Single` twins become these helpers.
- Lane specific ops: one body, `if constexpr (L == 1/2)` only where the instructions really differ; the dual
  wide load and `relLoad8` stay as they are (byte-identical code).
- Instruction order must stay the same as now: lane 0 then lane 1 per op.

## Phase 2: the same in `ExprEvalAvx2`

`YmmReg`, the `_AVX` macros; byte-identical code again.

## Phase 2a: the remaining single/dual pairs

- After the byte-identical phases 1-2, `if constexpr (LN == 1)` is left where single and dual use different
  instructions: sgn (dual: shared zero and +-1 registers, vblendvps), 8/16 bit loads (dual: one wide load +
  unpack), 8 bit stores (dual: both lanes packed in one store), relLoad4/8/16.
- Done byte-identically instead: the dual code is "two lanes at once", the single code "one lane", so each
  of these ops is a loop over lane pairs (the dual code on r[i], r[i+1]) plus the last, odd lane (the single
  code). LN = 1/2 emit the same code as before; any LN works structurally. Relative loads the same way
  (lane i at dx + W*i); for LN > 2 their border logic is unchecked for i > 0, `static_assert(LN <= 2)` stays.

## Phase 2b: right-aligned tail, unaligned loads

- The last group of a row starts at `planewidth - W*L` (W = 4 SSE, 8 AVX2) and overlaps already written
  pixels. Each output pixel depends only on its x/y and the inputs (no recursion, `@` variables are per
  pixel), so the overlapped pixels get the same values again. Same cost as the masked tail now.
- Removes the masked variants (`processingLoop<…, true>`, `doMask`): nothing is read or written past the
  row end. The single path stays for `optSingleMode` and narrow planes only.
- Needs:
  1. xcounter = `planewidth - W*L`, each input/output pointer rewound by `overlap * pixelsize` (per pointer:
     inputs can have different bit depths); `planewidth` is a JIT time constant, so constant `sub`s.
  2. Unaligned loads/stores (`movdqu`/`movups`), the start is not 16/32 byte aligned. jitasm emits exactly
     what is written (unlike MSVC intrinsics, which compile `_mm_load_ps` to unaligned loads anyway), a
     `movdqa` on an unaligned address faults. Switch all of them: no loss on current CPUs.
  3. Relative loads: `emitRelLoad4`/the 8 pixel fast path assume xcounter % 4 == 0 (e.g.
     `t = (dxh - planewidth) & 3`, "last group extends past the row end"). In the tail xcounter is a JIT time
     constant, so offsets and shuffles can be resolved at JIT time (no runtime `cmp newx`). Separate
     emitter, the riskiest part.
  4. Planes narrower than W*L: fewer lanes right-aligned when width >= W; width < W keeps the masked single
     group (or the C path).
  5. Spatial `x`/`X` follow from the rewound xcounter.
- JIT code changes: checked by output hashes (vs C and vs the old JIT) on the phase 0 corpus, widths
  1..40, relative loads in every border mode at the edges; speed on narrow and mod 1/mod 7 widths.

## Phase 3: dropped (2026-11-29)

One generator for SSE and AVX2 is not needed for either AVX-512 path (see phase 5) and would not be a complete
cleanup: loads, stores, sgn, the math macros (AVX2: FMA) and the relative loads stay ISA specific; a class template
over jitasm's function base needs `this->` on every instruction (two-phase lookup, GCC/Clang), or free functions
with `j.`. Saving ~300 lines for an extra layer: skipped.

## Phase 4: four lanes

- After 2b the tail is one full L lane group, no lane count/mask logic.
- Generic per-lane ops: lane i `spatialX + i*W` (constant table spatialX0..3), a load per lane at
  `i*W*pixelsize` (or the wide load + unpack if measured faster), stores packed in lane pairs (odd lane
  alone), `relLoad4` with lane offset `dx + i*W` (border logic rechecked for i > 0).
- AVX2 has 16 ymm: 4 lanes x stack depth + EXP/SIN temporaries spill (the jitasm allocator path of the
  2026-10 spill bug). Experimental there, measure before enabling.
- Benefit is uncertain: the JIT emits a whole op per lane (no instruction interleaving like a compiler), the
  out-of-order window (~320-512 entries) still overlaps the lanes of one op. FP add/mul/FMA: ~4 cycles latency,
  2/cycle -> ~8 independent ops needed to fill the ports; dual gives 2 chains, 4 lanes 4. Gain expected only on
  long dependent chains (exp, pow, sin); none for div/sqrt (throughput bound) or short, load/store bound
  expressions; spills can cost more than the gain.
- Tested only in an AVX-512 mode with 32 vector registers (decided 2026-11-29): with 16 registers the spills
  would dominate, no SSE/AVX2 4 lane experiment. If emission order turns out to limit it there: math macros
  emitting each step for all lanes (inner `for lane`), only then.

## Phase 5: AVX-512

Two steps, in this order:
1. "AVX2 with the AVX-512 register count": ymm0-31. No generator change, the AVX2 generator stays: jitasm gets 32
   allocatable vector registers (`NUM_OF_PHYSICAL_REG` is 16) and EVEX encoding for instructions using ymm16-31,
   only when AVX-512VL is available. Check: byte-identical JIT code while at most 16 registers are used (corpus).
   Then the AVX2 generator with LN = 4 in that mode (phase 4), measured.
   ABI: nothing new to save. Windows x64: only the low 128 bits of xmm6-15 are callee-saved (the prolog/epilog
   does it already); ymm/zmm16-31 and k0-k7 are volatile. System V: all vector and k registers volatile.
   vzeroupper stays needed and enough (clears above bit 127 of zmm0-15; zmm16-31 are not reachable from SSE
   code, no transition penalty). To check in jitasm: spill slot alignment (ymm 32, zmm 64 bytes with aligned
   moves; or spill with vmovups), EVEX only when an operand is ymm16-31/zmm/k (else VEX, byte-identical).
   Mode selection: CPU flags (SetMaxCPU avx2 / avx512base / avx512fast), no new Expr parameter.
2. Only if 4 x ymm with 32 registers looks promising: zmm (16 floats per register). The AVX2 generator templated on
   the register width (YmmReg / a new ZmmReg, W 8 / 16; widening loads and packing stores differ), jitasm: ZmmReg,
   probably opmask k registers (tail mask instead of the constant blend).

## Phase 6 (final, after everything else): x86 32 bit single lane

- x86 (32 bit) has 8 xmm/ymm registers (`NUM_OF_PHYSICAL_REG` = 8): dual mode (2 registers per stack element,
  plus zero, the constant pointer and the EXP/SIN temporaries) spills on nearly every real expression.
  Single lane (LN = 1) as the default there, whatever `optSingleMode` says.
- After phases 1-2 one line in `main()` (JITASM32: LN = 1). Needs a 32 bit dump build and baseline (the
  code changes: checked against the C path) and a speed check on real expressions, both ways.

## Order

The `AVS_EXPR_JIT_DUMP` hook stays (decided 2026-11-30): compiled only with the define, needed by the corpus and disasm.py.


Phase 0 -> 1 -> 2 -> 2a (mechanical, byte-identical) -> 2b -> 5.1 (jitasm: 32 ymm, EVEX) -> 4 (LN = 4 there,
measured) -> 5.2 (zmm, if worth it) -> 6 (x86-32 single lane).

## Status

- 2026-11-29: plan written. Phase 0 done: `AVS_EXPR_JIT_DUMP` hook in exprfilter.cpp, test build
  `avisynth-build/msvcjit`, corpus and baseline in `helper/expr_jit_check/` (3183 cases x 5 modes, ~1 min,
  deterministic: two runs identical). Baseline: JIT == C on all integer formats; Y32 tan/log/pow/atan2 differ
  (approximations). x86 (32 bit) not covered yet.
- 2026-11-29: phase 1 done: SSE `processingLoop<int LN, bool maskUnused>`, `Lanes<LN>` stack, 292 lines
  instead of 756; JIT bytes identical to the baseline in all cases.
- 2026-11-29: phase 2 done: AVX2 the same (565 lines instead of 1484 for both loops); the unused
  OneArgOp/TwoArgOp/CmpOp/LogicOp macros (14, single/dual/AVX variants) removed. JIT bytes identical to the
  baseline in all cases.
- 2026-11-29: phase 2a done: no `if constexpr (LN == 1)` left; lane pairs + odd lane for sgn, 8/16 bit
  loads, packing stores, relative loads. JIT bytes identical to the baseline in all cases.
- 2026-11-29: phase 2b done (variant B): the last group of a row has ceil(rest/W) lanes, right-aligned up to a
  multiple of 4 (xcounter % 4 == 0, so the runtime relative loads work unchanged), 0..3 pixels past the row end
  masked (maskValid). Planes narrower than one group: one masked group at 0 as before. Input loads / output
  stores unaligned (movdqu/movups, vmovdqu/vmovups), variables stay aligned. The JIT-time resolved tail (variant
  A, exact, no reads past the row end, ~85 lines) was dropped as too much code for the fraction of pixels.
  Outputs identical to the baseline in all cases (JIT code differs in 11011 case/mode pairs); speed unchanged
  within noise (1927x1080, 21x40000, 13x40000 Y8).
- 2026-11-29: phase 5.1 step 1 (encoder) done: jitasm.h XMM16..31/YMM16..31 ids, EVEX prefix when a VEX
  instruction uses one of them (same opcodes; W1 for vpaddq/vmovq; disp32 for every nonzero displacement, no
  disp8*N; asserts for vcmpps/vblendvps/vblendps/vmovmskps/vptest which have no EVEX vector form). Checked against
  MASM: helper/expr_jit_check/evex_test, 1155 cases equal (vmovq m64: alternative opcodes, run instead). Expr JIT
  code unchanged (corpus byte-identical). Next: allocator (32 registers per family, 0..15 constraint).
- 2026-11-29: phase 5.1 step 2 (allocator) done: NUM_OF_PHYSICAL_REG 32 on x64 (all families; gp/mmx/xmm masks
  unchanged: symbolic ids start at 32, code byte-identical), Frontend::vec_regs32_ (xmm/ymm mask 0xFFFFFFFF),
  L16() 0..15 constraint on vcmpps/vblendvps/vblendps/vmovmskps/vptest (pd too) only in that mode, vzeroupper use
  points 0..15 only, assert for xmm16+ in legacy SSE encodings, GetInstrCount(). Expr on AVX512_BASE: each AVX2 plane
  generated with 16 and 32 registers, the one with fewer instructions kept (the constraint splits live ranges and
  the allocator adds moves even when no register above 15 is used: math expression 406 -> 439 instructions with 0
  registers above 11). Corpus: outputs identical (7 modes incl. SetMaxCPU("avx2") 16 register code, byte-identical
  to before); 32 register code chosen in 34 case/mode pairs. Deep stack (17 live values) 1920x1080 Y8 8.1 -> 7.1 ms.
  Possible later: allocator keeps a variable's register across a constraint split (fewer moves).
- 2026-11-29: phase 4 measured: ExprEvalAvx2 lanes 1/2/4 (4 only with vec_regs32_; spatialX3/4 appended to the AVX
  table, user variable area 4 ymm, pixels per iteration per plane), forced only by AVS_EXPR_LANES=4 in
  AVS_EXPR_JIT_DUMP test builds. Corpus outputs identical with 4 lanes. 1920x1080 ms/frame, default (2 lanes, 16 or
  32 registers) -> 4 lanes (32 registers), i7-11700: deep (17 live) Y8 4.97 -> 4.83, Y32 2.47 -> 2.78 (more spills:
  4x17 > 32); sin/cos/pow/log Y8 7.35 -> 6.79, Y32 6.70 -> 6.59; simple x y + 2 / Y8 0.65 -> 0.75, Y32 noise;
  medium: same. Gain only on long dependency chains with few live values (2-7%), losses on short (memory bound)
  and register heavy expressions. Not enabled by default.
- 2026-11-29: zmm probe (helper/expr_jit_check/zmm_probe, intrinsics, i7-11700): math chains 1x/2x zmm 1.5-1.7x faster
  than Expr's 2x ymm, memory bound equal or slower; MVTools AVX-512 kernels on the same CPU 1.3-1.7x over AVX2.
  zmm step 1 (jitasm encoder) done: ZmmReg (R_TYPE_ZMM 9, symbolic 14 = +5), KReg k0..k7 (R_TYPE_K, physical, not
  allocated, skipped in PrepareCompile), O_SIZE_512, Mem512/zmmword_ptr, flags E_EVEX / E_EVEX_512 / E_EVEX_Z /
  E_EVEX_W1, opmask in the 5th operand ({k}, {k}{z}; merging masks read the destination), ~170 zmm and k
  instruction forms (arithmetic, FMA, logic, moves, masked moves, blendm, compares into k, widening loads,
  vpmovusdw/usdb, vcvtph2ps/ps2ph, vrndscaleps, insert/extract 32x4/64x4, vpmovm2d/d2m, kmovw/kandw/korw/kxorw/
  knotw/kortestw). evex_test: 3393 cases equal to ml64 (2238 zmm/k). Expr corpus byte-identical.
  Next: step 2 allocator (symbolic zmm: liveness, spills 64 bytes, register operator moves).
- 2026-11-29: zmm step 2 (allocator) done: zmm operands get use points, 64 byte spill slots (32 byte aligned,
  vmovups), register operator Move/Swap (vpxord)/Load/Store for 512 bit. Runtime test (evex_test ZAlloc): n = 4..48
  live symbolic zmm values with FMA chains, merge-masked adds and as256 views, 16 and 32 registers (spills at
  n >= 20 / 33): equal to a scalar reference. Generator note: a VEX encoded 128/256 bit instruction on the low part
  of a zmm value zeroes bits 511..256 (architectural), so the zmm generator must not use ymm/xmm VEX ops on live
  zmm values except where that is wanted.
- 2026-11-29: zmm step 3a: the *_PS_AVX macros are template member functions (R = YmmReg/ZmmReg) with width helpers
  (cptr, vcmp, vblendv, vround, movmsk_cmp_all); ymm code byte-identical. 3b: processingLoop<LN, mode, R>, mainT<R>:
  zmm loads (vpmovzxbd/wd, vmovups, vcvtph2ps), stores (vpmovusdb/usdw, vmovups, vcvtps2ph), relLoad16z (fast path
  or 4x emitRelLoad4 + vinsertf32x4), tail mask with k7, sgn per lane, vector masks through k7 (vpmovm2d/vpmovd2m),
  logexpconst_avx512 (64 byte rows). Forced by AVS_EXPR_ZMM=1 (test builds): 6208 zmm planes, outputs identical
  in all cases; default code byte-identical.
  Speed 1920x1080 ms/frame ymm -> zmm (i7-11700): deep Y8 5.3 -> 2.3, Y32 2.65 -> 1.65; sin/cos/pow/log Y8 8.1 ->
  4.65, Y32 7.1 -> 4.5; x y + 2 / Y8 0.72 -> 0.45, Y32 1.61 -> 1.69 (memory bound, noise); medium Y8 1.62 -> 1.0,
  Y32 1.60 -> 1.66 (noise). 8 bit gains also from the simpler loads/stores (vpmovzxbd, vpmovusdb).


### zmm step 4: direct opmask use (2026-11-29, awaiting commit)

Comparisons (`vcmpps k` + zero-masked `vmovups` of 1.0), `not`, `and` (masked compare), `or`/`xor` (`korw`/`kxorw`),
`?:` (`vblendmps`), `sgn` (two compares, zero-masked 1.0 then merge-masked -1.0), exp (masked `vsubps`), log (zero-masked
copy, masked `vsubps`), pow all-positive check (`kmovw`), tan (one `vpmovd2m` for both blends), atan2 (compare + blend,
NaN to 0 with a zero-masked move), fmod (masked `vaddps`). k7/k6 per lane, k5/k4 second set; vector masks kept for the
all-ones (NaN) results in log and fmod and the rare negative base branch of pow.
Checks: evex_test 4023 forms (new: `Zm,Z,M512` arithmetic, `Km,Z,M512` compare) == ml64; corpus outputs identical to
phase2b (MSVC and GCC), SSE/AVX2/C code byte-identical to z3c, zmm code of the 228 affected cases 179403 -> 167907 bytes
(atan2 -126 bytes per plane). Not benchmarked yet (machine busy).

### Phase 6 result (2026-11-30): dropped, x86 keeps the dual mode

Forced single lane on x86 measured (x86 dump build, AVS_EXPR_SINGLE32=0 for the old dual mode, i7-11700, 55 scripts
x AVX2/SSE4.2, 1920x1080): median +35% time. Single lane faster only with very many live values (ex_bilateral -11..-21%,
ex_median mostly); relative pixel filters (Sobel, box, ExTools edge/smooth/expand) +20..+86%. Spills in the dual mode
are cheap (L1, store forwarding), the dual mode has twice the independent work per loop pass and pays the per-load
address/convert overhead once per 2 registers. Reverted. Byproduct: the x86 JIT checked with the corpus (32 bit Python,
corpus.py: __stdcall C API, 8 byte AVS_Value): outputs identical to x64 in both modes.
