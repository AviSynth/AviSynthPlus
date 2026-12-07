# Float16 ("half") pixel format — plan

Status: Phase 1 done 2026-12-06 (uncommitted, after r5114): constants, predicates, V15, C API, frame allocation;
test `helper/float16/phase1.cpp` 584/584.
Phase 1 committed 4218eac9 (r5115). Phase 2 done 2026-12-06 (uncommitted): BuildPixelType bits=16.0 (GetBitsArg in
script.cpp, for the other bits parameters too), IsFloat16/IsFloatSample script functions, BlankClip half fill,
Info text, temporary errors (ColorBars*, Version, Expr format, Show* pixel_type, Overlay output), core/float16.h
(scalar C, bit-exact vs F16C: helper/float16/f16exact.cpp). Tests: phase2.cpp 87/87, tests_phase2.txt 41/41.
Phase 2 committed 72819192 (r5116). Step 3 (conversions, plan Phase 4) done 2026-12-06 (uncommitted): row library
convert/convert_float16.* (C, AVX2+F16C, NEON; padded rows, no tails; bit-exact all 2^32 on x86, qemu and RPi 5;
unroll measured useless, memory bound), ConvertBits (float strip buffer around the float32 functions),
convert_float16_wrap in convert_helper.h for ConvertToXXX (widen, call again with bits=32, narrow), ColorBars via
float32 + ConvertBits(16.0), VfW mapping. Tests phase4.cpp 319/319, tests_phase4.txt 39/39.
Committed: 096c4f60 (conversions), 112dcd52 (float range SIMD), 81e5aa4b (fused half range).
Phase 3 done 2026-12-07 (uncommitted): CENTRAL wrap (user decision, instead of per-filter calls), built-in functions
only (user decision): core/float16_wrap.*, modes per table + name lists in avisynth.cpp, hooked in
FilterConstructor::InstantiateFilter and the runtime branch of Invoke_. Format params (Expr, Overlay, Show*,
Version, CombinePlanes). Temporary errors removed. Test helper/float16/phase3.cpp 62/62, tests_phase3.txt.
Phase 3 committed. User (2026-12-07): the format-string catching in the wrap (format_param: Expr format, Overlay
output, Show*/Version/CombinePlanes pixel_type) is not liked: these filters go first in the native support, one by
one; when the last is native, remove format_param from float16_wrap. Order: Expr (Phase 5), the plane filters
(CombinePlanes, ExtractX, UToY, YToUV, PlaneToY: sample type + half fill values), Show*, Overlay output=, Version.
Each native filter: its entry leaves the name list (mode None), phase3-style test F(H) == float_to_half(F(W)).
Expr native done 2026-12-07 (uncommitted, head entry r5121): opLoadSrcF16/opStoreF16 (inherited from VS) wired up,
new opLoadRelSrcF16, SSE/AVX2/AVX-512 JIT with F16C (else C), both C interpreters (HalfPixel), ExprBits for the
expression semantics, copy/fill shortcuts, LUT off for half. Expr entry in the wrap list: None. Test phase5.cpp
501/501 (opt 1,2,3,5,6), expr_bench. Open: NEON JIT half (fcvtl/fcvtn in a64emit, 2-byte gather), aarch64 uses C. Earlier prep notes: `avisynth-build/NewFormatsPrep/hintsfor16bitfloat.md`
(pixel_type encoding check, 2026-08). This plan follows the 411/440/410 order of work
(`git log a6df94ab^..f0ab8f6f`: constants, string helpers, trivial filters, conversions, Expr/Layer/Overlay/Text,
then the I/O and the per-filter gaps).

## 1. The problem in one line

Until now `bits == 32` meant float and `bits == 16` meant 16 bit integer. Float16 has 16 bits and is float, so
neither the bit depth nor the component size (2 bytes, the same as 10..16 bit integers) tells the sample type.
Every place that decides "float or integer" from the bit depth, and every 2-byte dispatch, must now also look at
the sample type.

## 2. Decisions to make first

| # | Question | Recommendation |
|---|---|---|
| D1 | pixel_type encoding | Sample-bits code 3 (`3 << 16`), free and collision-free (checked in the prep notes). Code 4 stays reserved. |
| D2 | What `BitsPerComponent()` / `ComponentSize()` return | 16 and 2, like VapourSynth (`bitsPerSample=16`, `sampleType=stFloat`). A new predicate tells the type (D3). |
| D3 | New predicates | `VideoInfo::IsFloat16()` and a general "float samples" check (`IsFloatSample()`, true for 32 and 16 bit float). Name open: `IsFloat` exists for script values (`AVSValue::IsFloat`, script `IsFloat(val)`), so the script function needs another name. C API: `avs_is_float16`, `avs_is_float_sample` (API functions, no inline, see project_c_api_no_inline). Script: `IsFloat16(clip)`, `IsFloatSample(clip)`. |
| D4 | Format names | DECIDED 2026-12-06 (user): main names VapourSynth style CS_xxxPH, CS_YH, CS_YAH (script "YUV420PH", "YH", "YAH"), plus FFmpeg-style aliases like the existing F32 ones: "YUV420PF16", "RGBPF16", "YF16", "YAF16" (done in script.cpp). Sample bits CS_Sample_Bits_F16. VapourSynth style, "H" for half next to "S" for single: `YUV420PH`, `YUV422PH`, `YUV444PH`, `YUV411PH`, `YUV440PH`, `YUV410PH`, `YUVA420PH`..., `RGBPH`, `RGBAPH`, Y-only `YH` (float32 Y is `Y32`, alias `YS`; so maybe `Y16H`/`YH`), Y+alpha `YAH`. C++/C constants `CS_YUV420PH` / `AVS_CS_YUV420PH`... |
| D5 | How a script asks for Float16 in `bits=` parameters | The user's idea: a float-typed value. `bits=16` (int) stays 16 bit integer, `bits=16.0` or `bits=float(16)` means Float16. `bits=32` and `bits=32.0` both mean float32. Other float values (`8.0`, `10.0`): error. Needs the parameter type changed from `i` to `.` and an explicit `IsInt()` test: a `f` parameter would turn 16 into 16.0 (ints are forced to float for `f` parameters), and `AVSValue::IsFloat()` is true for ints too. Backward compatible: a float to an `i` parameter was an error before. Affects `ConvertBits`, `ConvertToYUV*`/`ConvertToPlanarRGB(A)`/`ConvertToY` `bits`, `BuildPixelType(bits=)`. A named format string (`ConvertToYUV420(bits=...)` alternative: `pixel_type="YUV420PH"` where a filter has one) is always possible as well. |
| D6 | Value conventions | Same as float32: full range luma/RGB 0..1, chroma -0.5..+0.5, limited float the same as float32 limited. Half has 11 significant bits: about 10-bit integer precision near 1.0, better near 0 (chroma, dark values). |
| D7 | Conversion rounding | DECIDED 2026-12-06 (user): follow the float32 rules. Two different steps: (a) to integer (half -> 8..16 bit): exactly as float32 -> integer today, trunc(x + 0.5), symmetric around zero where float32 is (chroma); half -> float32 is exact, so this is the float32 code after a widening. (b) Narrowing float32 -> half (also integer -> half, since e.g. 1000/1023 is not exact in half): picks one of two neighbouring half values; F16C (`_mm_cvtps_ph` immediate 0) and AArch64 `fcvtn` offer round to nearest even (or directed modes), not "ties away from zero". The two differ only on an exact tie (the float32 value exactly halfway between two half values), so nearest even is used here, and the C fallback is bit-identical to F16C and NEON (CLAUDE.md "same output on every CPU" rule). Inf/NaN kept, overflow -> Inf, half subnormals kept. |
| D8 | Old plugins | Cannot be detected: the core does not know the interface version a C++ plugin was built with. A plugin that checks `ComponentSize() == 2` or `BitsPerComponent() == 16` takes a Float16 clip as 16 bit integer: wrong output, no crash (the buffers have the same size). Plugins that compare `pixel_type` with a list (`IsYUV420P16()`, `CS_YUV420P16`) reject it, since code 3 differs from code 1. Documented, not enforced (as with large arrays: plugins that want the new thing use the new API). |
| D9 | Internal filters without Float16 code | DECIDED 2026-12-06 (user): temporary pre/post conversion, as YUY2 is handled in many filters: half input -> float32, the filter's float32 code, float32 -> half output. Removed filter by filter as native half code arrives. Deny (error) only where a wrap means nothing (see Phase 3). Never silent int16 processing. |
| D10 | Script value type | DECIDED 2026-12-06 (user): no half `AVSValue` type. Values (colors, thresholds, `Expr` constants, frame properties) stay float/double; the filter converts them to half when it writes pixels. VapourSynth has no half value type either (its frame properties are int, float (double), data, ...). |
| D12 | Arithmetic precision | DECIDED 2026-12-06 (user): no calculation in half, ever. Native half code loads half, widens to float32 in registers (F16C `vcvtph2ps`, NEON `fcvtl`, C), computes in float32, narrows once at the store: as integer paths already do when they load integers to float and convert back. Half arithmetic (AVX512-FP16, ARMv8.2 FP16 `fadd h`) is not used: with 11 significant bits a resampler's multi-tap sum or a blend would lose several bits per operation. One rounding per output sample, at the store, so the result equals the wrap (Phase 3). |
| D11 | Interface version | DECIDED 2026-12-06 (user): a full step, V15. |

## 3. Phases

### Phase 1 — constants and VideoInfo (avisynth.h, avisynth_c.h, interface.cpp)

- `CS_Sample_Bits_F16 = 3 << CS_Shift_Sample_Bits`; update the bit-map comment (`avisynth.h:683`, "011 => 16 bit
  float, 100 => reserved"). Same in `avisynth_c.h` (`AVS_CS_SAMPLE_BITS_F16`).
- The tables: `componentSizes[3]` 0 -> 2 (3 copies in `interface.cpp`, lines 266, 387, 480),
  `componentBitSizes[3]` 0 -> 16 (line 504). Put the tables in one place first (they are repeated).
- Format constants for every family and subsampling (D4), YUVA and planar RGBA included.
- `IsFloat16()`, `IsFloatSample()`: `VideoInfo` methods through `AVS_Linkage` (new entries in the reserved area,
  `AVS_LinkCallOptDefault(..., false)` so a plugin on an older core gets false), C API functions,
  interface version V15 (D11).
- Checks other than the bit tables that look at the sample bits: `IsSameColorspace`, `BitsPerPixel`,
  `IsPlanar*`/`Is420`... (should be unaffected, they mask the family, but verify).

### Phase 2 — string helpers and display

- `script.cpp` pixel type name table (around line 1622: `"YUV420PS"`, `"Y32"`, `"RGBPS"`...): name <-> pixel_type
  both ways, all new names and aliases.
- `BuildPixelType` (`script.cpp:344`, name builder at `script.cpp:2846`): `bits=16.0` (D5), or a `float=true`
  parameter; the name suffix `PH`/`H`.
- `PixelType(clip)`, `BitsPerComponent(clip)` (16), new `IsFloat16`/`IsFloatSample` script functions.
- `Info()` (`filters/info.cpp`): "Float16" / "16 bit float" in the format line.
- `Version()`, `ColorBars`, `BlankClip`: `BlankClip(pixel_type="YUV420PH", colors=[...])` needs float -> half for
  the fill value. `ColorBars` can generate float32 and convert.
- Frame property `_ColorRange`: same rules as float32.

### Phase 3 — pre/post conversion for every internal filter (the wrap)

Why it works well for half: float32 and half share the value conventions (D6), so a filter's parameters
(thresholds, colors, levels) mean the same for both: nothing to rescale, unlike the YUY2 wrap. half -> float32 is
exact, and the float32 -> half rounding at the end is the same one a native half filter does when it stores
its float32 result. So a native half implementation that runs the same float32 math per row gives bit-identical
output: the wrap is the reference, and every later native version (Phase 6) is a speed optimization tested
bit-exact against it.

One helper, called first in the `Create` function of each filter:

```cpp
// in Create(args, ...): if any clip argument is Float16, convert the clip arguments to float32,
// invoke the same function again by name with the same arguments, convert the result back to Float16
if (AnyFloat16Clip(args)) return InvokeFloat16Wrapped(env, "FilterName", args, arg_names);
```

The second call sees float32 clips only, so it does not recurse. The conversions are ordinary filters
(`ConvertBits`), cached and MT like any other, frame properties kept.

Not wrapped:
- byte-agnostic filters: they work on half as they are (list below);
- converters (`ConvertBits`, `ConvertTo*`) and `Expr`: native from the start (Phases 4, 5);
- filters that return no clip (`AverageLuma` and the other conditional functions, `PlaneMinMax`...): only
  the input conversion (pre, no post);
- filters whose output format is not the input's (`ConvertTo*`-like filters, `Histogram` modes that output
  8 bit...): pre only, the output stays what the float32 path makes;
- sources: `BlankClip`/`ColorBars` generate float32 and convert, or write half directly.

Cost: two extra frame passes per filter, memory-bound (F16C/NEON conversion). A chain of N wrapped filters
converts 2N times; native half code removes them where it matters.

Deny (error) remains only for paths where neither works, e.g. VfW export (Phase 7).

Old sweep notes, still needed for the native versions (Phase 6) and to check the wrap covers everything:

Counted on 2026-12-06 in `avs_core`:

- 112 tests of `pixelsize`/`ComponentSize() == 2` in 17 files, plus `switch (pixelsize) case 2:`
  (each would run the uint16 path on half data);
- 168 "float" tests by `== 32` / `ComponentSize() == 4` / `pixelsize == 4` (largest: `layer.cpp` 21,
  `levels.cpp` 17, `merge.cpp` 13, `histogram.cpp` 9, `convert_planar.cpp` 9, `convert_bits.cpp` 9, overlay
  `OF_*` 30 together);
- 190 tests `== 16` that mean "16 bit integer" (65535 as the maximum).

The `== 16` and `== 2` tests inside a filter need no `&& IsInteger` each: the wrap sits first in `Create`,
before any of them runs, so a wrapped filter never sees half data. The usual constructor format checks do not
do this job by themselves: "8..16 bit or float" tests are written as `BitsPerComponent() <= 16` or
`ComponentSize() <= 2` (half passes), and many filters have no bit depth check at all. The inner sites matter
only in a filter that gets native Float16 code (Phase 6): there every `== 16`, `== 2`, `case 2:` and `== 32`
is read again.

Method, the same as the 411 -> 440/410 sweep (`status440and410.md`): go through every registered function
(the `AVSFunction` tables), add the wrap call or put the filter on the byte-agnostic / pre-only list; then a
script test that calls each filter with a half clip and compares with the float32 result converted to half.

Byte-agnostic filters work as they are and only need a test: `Crop`, `FlipVertical`/`FlipHorizontal`,
`Turn*`, `Stack*`, `Trim`, `Splice`, `Interleave`, `Select*`, `AssumeFPS`, `Loop`, `Reverse`,
`SeparateFields`/`Weave`, `DoubleWeave`, `SwapUV`/`UToY`/`YToUV`/`CombinePlanes`/`ExtractX`, `Echo`, `Cache`,
`Prefetch`. Watch the ones that write a value: `AddBorders`/`LetterBox` (border color), `FlipHorizontal`
(2-byte swap only, fine), `Blackness`.

### Phase 4 — ConvertBits and the ConvertTo* bits parameter

- New paths: half <-> float32 (the core of everything), integer <-> half through float32 rows (convert a row to
  float32 in a temp buffer, then to half: no second full frame).
- `ConvertBits(16.0)`, `ConvertBits(32)` from half; `fulls`/`fulld`/`truerange` as for float32; no dither for
  a float target; `dither` from half to integer works as from float32.
- `ConvertToYUV*`/`ConvertToPlanarRGB(A)` with half input: convert to float32 inside first (the converters'
  float paths), output half with `bits=16.0`.
- Code paths: C (bit-exact software conversion), x86 F16C (`_mm_cvtph_ps`/`_mm_cvtps_ph`, flag `CPUF_F16C`
  exists in `cpuid.h:77`), SSE2-only CPUs: the C path (or an SSE2 integer version later), AArch64 NEON
  (`vcvt_f32_f16`/`vcvt_f16_f32`, always present on AArch64; no FPCR change needed for round to nearest even).
- Test: all 65536 half values -> float, and all 2^32 float bit patterns -> half, C vs F16C vs NEON, bit-exact.

### Phase 5 — Expr

The VapourSynth heritage is already there: opcodes `opLoadSrcF16`, `opStoreF16` (`exprfilter.h:79,84`) and JIT
code with `vcvtph2ps`/`vcvtps2ph` in the SSE and AVX2 emitters (`exprfilter.cpp:1734,1876,2913,3062`, marked "not
supported in avs+"). Missing:

- `getLoadOp`/`getStoreOp` (`exprfilter.cpp:5040-5060`) choose by `BitsPerComponent()` only: add the half case.
- The SSE emitter uses VEX `vcvtph2ps`: use it only when F16C is present; without F16C the C interpreter.
- No relative load for half (`opLoadRelSrcF16`, pixel neighbours `x[-1,0]`): new opcode, all emitters.
- The C interpreter (`exprfilter.cpp:4154`, `4447`) and the NEON JIT (`aarch64/expr_jit_neon.cpp`: `fcvtl`,
  `fcvtn`) need the load/store cases.
- AVX-512: `vcvtph2ps zmm, ymm` (`EVEX`) in the zmm emitter.
- `format=` accepts the new names; `scale_inputs` treats half as float (no scaling); `clamp_float` /
  `clamp_float_UV` apply to half output as to float32 output; `range_max`, `ymin` etc. as for float.
- Computation stays float32 inside, as in VapourSynth.

### Phase 6 — native half code, filter by filter (speed; the long-term goal: almost all filters)

Candidates, in order of use: resizers (`resample.cpp`: half rows -> float32 rows -> the float kernels -> half),
`Merge`/`MergeChroma`/`MergeLuma`, `Overlay`/`Layer`/`Mask` (blend_common float paths), `Levels`/`Tweak`/
`Limiter`, conditional functions (`AverageLuma` etc., `conditional_functions.cpp` 8 sites), `Histogram`,
`Text`/`Subtitle`. Each: half -> float32 in registers or a row buffer (F16C / NEON / C), the float32 code,
float32 -> half at the store (D12: no half arithmetic, no frame-sized float32 copy; that is the difference from
the wrap). Output must be bit-identical to the wrap; then the filter's wrap call is removed.

### Phase 7 — I/O and outside the core

- VfW export (`main.cpp`): no FourCC for half planar. `ReadFrame` already maps 32 bit float 4:2:0/4:2:2/4:4:4
  silently to 16 bit (`ConvertBits(16)`); do the same for half once ConvertBits reads it (Phase 4), in all four
  hunks (`GetStreamInfo`, `ReadFormat`, `ReadFrame`, `Read2`). Until then a half clip there would be exported as
  16 bit integer: no script can make one before Phase 2.
- `ImageReader`/`ImageWriter` (DevIL), `RawSource`: no half.
- AviSource: no.
- C loader sample (`distrib/FilterSDK/c_loader`) and AvsPmod3: format names, `avs_is_float16`.
- Frame server hosts (ffmpeg, VirtualDub): they see an unknown pixel_type and refuse it; nothing to do.

### Phase 8 — documentation and change logs

- `FilterSDK`: VideoInfo pages (C++ and C), the pixel_type bit map, the new constants, `IsFloat16`/
  `IsFloatSample`, the old-plugin note (D8).
- Script reference: `ConvertBits` (`bits=16.0`), `ConvertTo*` `bits`, `BuildPixelType`, `PixelType`, `Expr`
  (load/store, `format`), the format list page, which internal filters run native half and which go through
  the float32 wrap (a speed note, the output is the same).
- `changelist377.rst` / `readme_history.txt` (or the next version's pages, depending on the release plan).

## 4. Order of commits (as for 440/410)

1. Constants, tables, predicates, C API, interface version (Phase 1).
2. Names, `BuildPixelType`, `PixelType`, script predicates, `Info` (Phase 2).
3. Half <-> float32 conversion library (C, F16C, NEON) + exhaustive test tool in `helper/`.
4. `ConvertBits` and the `bits` parameters (Phase 4): the wrap needs them.
5. The wrap helper + the sweep (Phase 3), with the byte-agnostic list tested.
6. Expr load/store, all emitters (Phase 5).
7. `BlankClip`/`ColorBars`.
8. One commit per filter of Phase 6.
9. Docs at each step; change log entries with each commit.

## 5. Risks and notes

- The sweep is the largest piece and the easiest to get wrong: a filter left out of the wrap with a `case 2:`
  processes half as integer without an error. Test every registered filter with a half clip against the
  float32 result converted to half (a script list like `helper/array_bench/tests.txt`); a filter that is
  neither wrapped nor listed fails that test.
- `vcvtps2ph` immediate 0 = round to nearest even; immediate 4 would use MXCSR. Use 0 everywhere.
- MSVC: `_mm_cvtph_ps` compiles without `/arch:AVX`; call it only after the `CPUF_F16C` check (the F16C code in its
  own file, like the AVX2 files, to keep VEX code out of SSE2 functions: the COMDAT rule).
- 32-bit builds: nothing special (2-byte samples as for 16 bit integer).
- No C++23 `std::float16_t`: storage is `uint16_t`, conversion is explicit.
