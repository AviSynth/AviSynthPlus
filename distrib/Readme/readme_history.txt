Avisynth Plus change log
------------------------
Source: https://github.com/AviSynth/AviSynthPlus

This file contains all change log, with detailed examples and explanations.
The "rst" version of the documentation just lists changes in brief.
For online documentation check https://avisynthplus.readthedocs.io/en/latest/

Actual:
https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/changelist377.html

2026xxxx 3.7.6.r51XX (pre 3.7.7)
--------------------------------
All changes since r5191, in short (details: "3.7.7 development" below):
- VideoFrame::GetPixelType() was wrong for 4:4:4 and 4:4:0 after propSet, Crop, SeparateFields, SwapUV (#534).

20261223 3.7.6.r5191 (pre 3.7.7)
--------------------------------
All changes since r5173, in short (details: "3.7.7 development" below):
- Frame cache: cycles longer than 64 frames (play loops, bookmarks, scrubbing) reserve the memory of the whole
  cycle, all reservations together within half of SetMemoryMax. The range played again from the start, each time
  further, filled the 4 GB again from the 30 s round on (flossy_cake, doom9 p=2053630: play to 10, 15, ..., 40 s):
  the 720p cache right after the source caught up with it and took 3.5 GB, the same speed. Now 0.5 GB (3.7.5
  452 MB).
- ConvertToRGB32, ConvertToRGB24 from 8-16 bit planar YUV(A): one filter instead of the 4:4:4 -> planar RGB ->
  packed RGB chain, the same output. AVX2, AVX-512, NEON. RGB32 about 2-6x quicker (2160p YV12, default bicubic, one
  thread: AVX2 16.3 -> 4.9 ms, AVX-512 10.5 -> 3.9 ms).
- Two-part matrix string for YUV <-> RGB: ConvertToRGB32("709:f=>rgb:l"), ConvertToYUV444(matrix="rgb:l=>709:l").
- YUV to YUV matrix conversion: ConvertToYUV444(matrix="601:l=>709:l"). Only the matrix, not the primaries: acceptable
  for 601 <-> 709, not recommended for 2020.
- Planar YUV <-> RGB conversions, aarch64: NEON code instead of the compiler-vectorized C, the same output. Raspberry Pi 5,
  1080p: 8 bit 187 -> 359 fps, 10 bit 172 -> 354 fps.
- Script parser: 58 function calls nested into each other overflowed the 1 MB stack on x64 (error or crash), now more
  than 600 work. Script function calls nested into each other need less stack, too.
- Script parser: 60fps=24 is an error, it silently set a variable "fps".
- ConvertFPS(0.01, zone=0): endless loop, now an error. ConvertFPS crash with a 0 fps source: now an error.
- ConvertToY(bits=16), ConvertToY8 from Y or YUY2: bit depth was not changed.
- Clang on Linux: the build links the C++ library it compiles with, libc++-dev is not needed any more.

20261220 3.7.6.r5173 (pre 3.7.7)
--------------------------------
All changes since r5164, in short (details: "3.7.7 development" below):
- Fix: BlackmanResize: keep_center and placement had no effect. Its signature has one more parameter (taps)
  before force than the other resizers, but keep_center was read from the force slot and placement from the
  keep_center slot. A value of the wrong type gives the default, so keep_center was always true and placement
  always "auto" (a debug build asserted). Existed since 3.7.4.
- Fixed docs: MaskHS and Tweak
- Fix: Amplify, AmplifydB, Normalize, MixAudio: the factor is kept in double, each sample multiplied in double and
  rounded once. Was a 17 bit fixed point factor for 16/32 bit integer audio: a gain error on 32 bit (24 bit
  sources: FLAC, PCM, TrueHD), overflow from +84 dB, silence below -108 dB. Same output on every CPU; new AVX2
  and NEON code: x64 with AVX2 up to 4.5x quicker, 16 bit on ARM64 slower (double lanes only). Existed since
  classic AviSynth.
- New $Plugin!<name>!Params$ global variable for hosts (AvsPmod calltips): the parameter strings of every overload
  of a function, one per line. $Plugin!<name>!Param$ is unchanged (the last registered overload).
- The main form of overloaded built-ins (AssumeFPS, ChangeFPS, MergeChroma, Assert, SetFilterProp, ...) is
  registered last, so $Plugin!<name>!Param$ gives it. No call picks another overload.
- Frame cache: a range played again from the start, each time further (play to 10 s, back to the start, to 15 s,
  to 20 s, ...) no longer fills the whole SetMemoryMax budget with one cache that gives no hits afterwards
  (flossy_cake, doom9 p=2053614: 1080p/4K resizes with Prefetch(4), r5164 4 GB, now 600-950 MB; 3.7.5 490 MB).
  A frame coming back counts as steady reuse only while the cache is catching up with it. See "Frame cache
  sizing" below. Other access patterns are unchanged.

20261209 3.7.6.r5164 (pre 3.7.7)
--------------------------------
All changes since r5111, in short (details: "3.7.7 development" below):
- avisynth.h: the Avisynth Neo interface (INeoEnv, PNeoEnv, about 220 lines) moved into the core,
  avs_core/core/NeoEnvironment.h (like CompatEnvironment.h): it was never a stable plugin API, and only the
  unofficial CUDA plugins use it. avisynth.h keeps the INeoEnv forward declaration and the GetNeoEnv slot of
  AVS_Linkage, so built plugins work as before; a plugin source using PNeoEnv needs a copy of that header.
- Arrays passed to functions are no longer copied over and over: to a script function 13 whole-array copies per
  call, now 1 (the variable read); to a built-in or plugin function 9, now 2; b = a 5, now 1. Per call at
  10 / 100 / 1000 elements: f(a) 5.9 / 18 / 119 us -> 4.9 / 4.9 / 15 us, IsArray(a) 4.5 / 14 / 76 us ->
  3.5 / 4.9 / 21 us. A core-only AVSValue move, no interface change: plugins receive the same arguments.
- Arrays can have more than 32767 elements per level (up to 2147483646, memory permitting; before: an error
  since r5024, a crash before that). Plugins see such arrays through the API: C++ plugins (IsArray, ArraySize,
  operator[] through AVS_Linkage) without a rebuild, C plugins with avs_val_is_array, avs_get_array_size,
  avs_get_array_elt (V11). Reading the AVS_Value fields directly (inline avs_is_array, avs_array_size) shows
  no array. AviSynth 2.5 and pre-V11 C plugins get an error when such an array is passed to them.
- Interface version 15: 16 bit float (half) pixel formats in the API, the first step of Float16 support: the
  constants (CS_YUV420PH..., C: AVS_CS_YUV420PH...), VideoInfo::IsFloat16 / IsFloatSample (C: avs_is_float16,
  avs_is_float_sample), frames of these formats can be created. Script names YUV420PH ... RGBPH, YH, YAH with
  FFmpeg-style aliases YUV420PF16 ... RGBPF16, YF16, YAF16 (like the F32 ones).
- 16 bit float, step 2 (scripts): BuildPixelType(bits=16.0) gives "YUV420PH" etc., new IsFloat16(clip) and
  IsFloatSample(clip), BlankClip makes 16 bit float clips with the right values, Info shows "16 (float)".
  (Step 4: every built-in filter takes 16 bit float, see below.)
- 16 bit float, step 3 (conversions): ConvertBits(16.0) to 16 bit float, and from 16 bit float to any bit depth;
  ConvertToYUVxxx / ConvertToY / ConvertToPlanarRGB(A) take 16 bit float sources and bits=16.0; ColorBars makes
  16 bit float. All of them give the 32 bit float result, rounded once to 16 bit float. x86 (F16C) and ARM64
  (NEON) code, both bit-identical to the C code.
- ConvertBits, 32 bit float range change (fulls != fulld, 32 or 16 bit float): AVX2 and AVX-512 code with FMA.
  Up to 1 ULP different from the C/SSE2 code (one rounding instead of two). Whole 32 bit float frames: the same
  speed (memory bound); it serves the 16 bit float rows, which stay in the cache.
- ConvertBits, 16 bit float range change (half -> half, half <-> 32 bit float with fulls != fulld): one fused pass
  on AVX2 and AVX-512 CPUs (load, widen, FMA, narrow, store), no row buffer. The same output; 0-10% quicker.
- 16 bit float, step 4: every built-in filter takes 16 bit float clips. Those without 16 bit float code (Resize,
  Merge, Levels, Overlay, Layer, Subtitle, Expr...) get their input as 32 bit float and their 32 bit float result
  back as 16 bit float: the same as the filter's 32 bit float result rounded once. Filters that only move pixels
  (Crop, Trim, Stack..., Turn) keep 16 bit float. Plugins get the clip as it is.
- 16 bit float, step 5: Expr loads and stores 16 bit float itself (format="YUV420PH" too), in the x86 JIT
  (with F16C), the ARM64 NEON JIT and in C. 4K 4:2:0: 4-5 ms per frame in the x86 JIT, quicker than 32 bit float
  (7-8 ms); RPi 5 NEON 9 ms (32 bit float 12 ms).
- 16 bit float, step 6: the plane filters (ExtractX, UToY/VToY, UToY8/VToY8, PlaneToY, YToUV, CombinePlanes, SwapUV)
  take 16 bit float themselves: no float32 conversion around them.
- 16 bit float, step 7: ShowRed/Green/Blue/Alpha, ShowY/U/V take 16 bit float themselves; pixel_type="yuv420",
  "y", "rgbp" give the 16 bit float format (YUV420PH, YH, RGBPH) from a 16 bit float source.
- 16 bit float, step 8: Overlay handles 16 bit float itself: it computes in 32 bit float and rounds the result to
  16 bit float once (output="YUV420PH" too).
- 16 bit float, step 9: Version makes its 16 bit float clip itself (pixel_type="YH", or from clip=): the 32 bit
  float text, rounded once, as ColorBars.
- 16 bit float, step 10: the resizers (PointResize ... UserDefined2Resize) handle 16 bit float themselves: the
  32 bit float result rounded once, as before, but 1.5-6x quicker (4K, one thread); a vertical-only resize is
  quicker than in 32 bit float.
- 16 bit float, step 11: Merge, MergeChroma, MergeLuma handle 16 bit float themselves (the 32 bit float result
  rounded once, as before). MergeLuma refuses a 16 bit float and a 16 bit integer clip together.
- 16 bit float, step 12: Levels, Limiter, RGBAdjust handle 16 bit float themselves by a table per plane (16 bit
  float has 65536 values), made by their own 32 bit float code: the same result as before. 4K, one thread:
  Levels with gamma 7 -> 118 fps (x86) and 4 -> 55 fps (RPi 5), RGBAdjust 5-8 -> 58-68 fps, Limiter 46 -> 127 fps.
  dither=true, Limiter show=, RGBAdjust analyze= / conditional= compute in 32 bit float as before.
- RGBAdjust, 32 bit float: a channel with gamma 1 (the default) skips pow (pow(x, 1) is x: the same output).
  4K RGBP, one thread, RGBAdjust(1.2, 0.9, 1.1): 10 -> 43 fps (x86), 1.8 -> 20 fps (RPi 5).
- 16 bit float, step 13: ColorYUV, Invert, Greyscale (YUV) handle 16 bit float themselves by the same per plane
  tables: the same result as before. 4K, one thread: ColorYUV with gamma 30 -> 135 fps (x86), 8 -> 55 fps (RPi 5).
  ColorYUV analyze= / autowhite= / autogain= / conditional= / showyuv=, Greyscale on RGB: as before.
- 16 bit float, step 14: the runtime functions (AverageLuma, *Difference, *PlaneMax..., PlaneMinMaxStats) read
  16 bit float themselves: same results, 1.3-2.4x quicker in ScriptClip.
- 16 bit float, step 15: Layer computes only the overlay's window (2-2.5x quicker), ResetMask, MergeRGB/MergeARGB
  handle 16 bit float themselves (the same result as before). Fix: Layer crash at an odd x/y on subsampled YUV.
- 16 bit float, step 16: Text, Subtitle, ShowFrameNumber/SMPTE/Time, propShow draw on 16 bit float directly (the
  same result, 4-7x quicker); Info shows the 16 bit float format; ShowCRC32 checksums the 16 bit float bytes.
- 16 bit float, step 17: AddAlphaPlane handles 16 bit float itself (the same result as before).
- 16 bit float, step 18: Bob handles 16 bit float itself (its resizers load and store 16 bit float).
- 16 bit float, step 19: AddBorders, LetterBox handle 16 bit float themselves (the same result as before).
- 16 bit float, step 20: Tweak, MaskHS handle 16 bit float themselves (the same result as before). 4K, one
  thread: Tweak 38 -> 52 fps (as fast as 32 bit float).
- 16 bit float, step 21: Blur, Sharpen, TemporalSoften handle 16 bit float themselves (the same result as before).
  4K, one thread: Blur 36 -> 125 fps (32 bit float: 46), Sharpen 29 -> 104 fps.
- Fix: FlipVertical, FlipHorizontal on YA clips left the alpha plane uncopied (existed since 3.7.6).
- 16 bit float, step 22: ConvertFPS handles 16 bit float itself (the same result as before), 4K 4:2:0 blend
  11.9 -> 3.4 ms per frame; ConvertBackToYUY2 off the wrap (it calls ConvertToYUY2).
- 16 bit float, step 23: Mask, ColorKeyMask, Subtract handle 16 bit float themselves (the same result as before).
- Fix: ColorKeyMask, 32 bit float: everything darker than the key color was keyed (existed since r2487).
- 16 bit float, step 24: Dissolve, FadeIn/Out/IO (all variants) handle 16 bit float themselves (the same result
  as before). 4K 4:2:0: Dissolve 11.2 -> 5.0 ms per frame, FadeOut 7.1 -> 3.5 ms.
- 16 bit float, step 25: ReduceBy2 (all 3), MultiOverlay, SkewRows handle 16 bit float themselves. 4K 4:2:0:
  ReduceBy2 5.5 -> 2.6 ms per frame.
- Fix: MultiOverlay on YA clips stopped with an error (existed since 3.7.4).
- 16 bit float, step 26: GeneralConvolution handles 16 bit float itself (the same result as before). 4K 4:2:0,
  luma: 3x3 13.7 -> 10.0 ms per frame, 5x5 22.9 -> 19.2 ms.
- 16 bit float, step 27: Histogram handles 16 bit float itself (the same result as before), the last built-in
  filter on the float32 wrap. 4K 4:2:0: classic 11.1 -> 8.4 ms per frame, luma 5.9 -> 2.3 ms.
- 16 bit float, step 28: VfW export checked (as 32 bit float: 16 bit integer YUV, RGB64 with
  OPT_Enable_PlanarToPackedRGB). ImageWriter and the VirtualDub filter proxy refuse 16 bit float.
- Fix: VirtualDub filter proxy, 32 bit float input: the error said "colorspaces are supported" (existed since 3.4.0).
- C API loader examples: the clip line shows the sample type (16 bit float has 16 bits per component too).
- Blur, Sharpen, planar formats: both passes in one filter on strips of rows (the same output). 4K, one thread:
  2-2.5x quicker (4:2:0 8 bit 186 -> 450 fps, 16 bit 87 -> 178, 32 bit float 47 -> 108).
- Blur, Sharpen, planar: AVX2 32 bit float, AVX-512 8-32 bit (float: FMA, 1 ulp). 4K 4:2:0, one thread, AVX2 / AVX-512:
  32 bit float 108 -> 133 / 150 fps, 16 bit float 125 -> 160 / 185, 16 bit 178 -> 183 / 205.
- AvsPmod (Fast Clip, gispos, doom9 p=2053182): a clip made on one host thread while another host thread was inside
  a frame request got no frame caches: the refresh did not return for minutes and playback stayed slow. The
  per-call state is kept per OS thread now (existed since 3.6.0).
- Frame cache: a branch used for a few seconds keeps its source frames while another branch runs alone for minutes
  (ScriptClip switching TDecimate / ChangeFPS, doom9 p=2053179): clip2 after 60 s of clip1 18-20 -> 4.5 ms per frame.
- Frame cache at the SetMemoryMax limit (gispos, AvsPmod 800-frame play loop on QTGMC + 1080p resize): the loop no
  longer freezes (3rd round 470 ms per frame at 6.4 GB with a 4 GB limit), it is cached where it fits: 2.9 ms per
  frame at 2.5 GB, with SetMemoryMax(1024) 3.3 ms at 680 MB (existed since 3.4.0).
- Arrays: indexed assignment a[i] = v, a[i, j] = v, d["key"] = v, a[] = v (append), global g[i] = v; reads and the
  ArraySet family no longer copy the whole array. Per operation, before -> now, 10 / 100 / 1000 elements:
  read 5.4 / 14 / 95 us -> 0.2 us, set 6 / 20 / 157 us -> 0.2 us, append 5 / 13 / 80 us -> 0.2 / 0.6 / 3.5 us.
  ArraySize(a) copies nothing (4 / 15 / 65 us -> below 1 us), a = ArraySort(a) sorts in place.
  More than 32767 elements: an error instead of a crash (since 3.6.0).
- UTF-8 scripts with BOM: Import and Eval accept them, and file names and texts in them are UTF-8 without
  utf8=true; a utf8 parameter for every core function and bundled plugin that takes a file name. Interface 14.2.
- Fixes: AviSource("x.avs") under Prefetch ("Not supported frame data transfer" with OnCPU in the opened script);
  TimeStretch with 17-32 audio channels crashed (SoundTouch 2.4.1, since 3.7.4); WriteFileEnd ignored "local";
  AddAutoloadDir kept a folder twice; macOS/Linux hosts built with libc++ can catch AvisynthError and NotFound
  again (missed since r5024 exports only the C API).
- Fixes: BlankClip, AddBorders, LetterBox, YUVA 10-16 bit: the alpha of color is full range (255 -> 1023 / 65535;
  an opaque color was not quite opaque); SkewRows above 8 bit: the padding is mid grey, not byte 128 (since 2016).
- Windows installers: each x86/x64 installer has a _no_vcredist twin without the VC++ redistributable (install it
  yourself; links in the release notes). ImageSeq's DevIL chain: xz 5.8.5, libdeflate 1.27 (XP: 1.25).

20261201 3.7.6.r5092 (pre 3.7.7)
--------------------------------
TL;DR, the most important changes since r5024 (details: "3.7.7 development" below):
- Expr, new JIT code generators:
  - aarch64 (Linux, Windows on ARM64, macOS): NEON JIT instead of the C interpreter, for everything
    the x86 JIT handles; 4-9x faster for simple expressions, 12-35x for relative pixel kernels (Raspberry Pi 5).
    The math functions give exactly the x86 AVX2 results. Details: "Expr, aarch64" below.
  - x64 AVX-512 CPUs: AVX-512 (zmm) JIT code, 16 pixels per register: 1.6-2.3x faster (memory bound float: equal).
- Audio filters no longer serialize Prefetch (MT_NICE_FILTER with a GetAudio lock instead of MT_SERIALIZED):
  ResampleAudio, Normalize, GetChannel, ConvertToMono, MergeChannels, MixAudio, EnsureVBRMP3Sync (regression of
  3.7.3), about 5.5x quicker after a Prefetch(8) video chain; the same for SSRC, SuperEQ, TimeStretch (4-6x),
  ChangeFPS (up to 6x) and WriteFile/Compare (about 4x). SSRC, SuperEQ and TimeStretch keep a 4 second output
  history: a second reader (an audio visualizer under Prefetch) gets the same samples without a restart (SuperEQ
  80.5 s -> 12.7 s).
  Srestore and other stateful runtime scripts: put Prefetch before them, see below.
- Audio correctness:
  - SSRC no longer leaks memory on seeking, and after a seek its audio is the same as a sequential read (it was
    shifted by up to one input sample); no uninitialized reads (existed since 2003).
  - SuperEQ after a seek, and SuperEQ and TimeStretch with two readers: the audio is bit-identical to a sequential
    read (SuperEQ restarted on every request after the first seek, since 2003; TimeStretch differed in 94% of the
    bytes with two readers).
  - Loop, SelectRangeEvery: the audio follows the video when a frame is not a whole number of samples (29.97 fps
    at 48000 Hz) and no longer depends on how it is requested; Dissolve with overlap 0: the last sample of the
    first clip. ResampleAudio: undefined behaviour (overlapping memcpy) removed.
  - Crash or wrong samples with two threads reading audio (an audio visualizer under Prefetch and the host): the
    audio cache (since 3.7.3) and ConvertAudioToFloat and the other sample type conversions (since AviSynth+ MT).
- Frame cache and Prefetch: two filters reading the same clip a few frames apart are cached again, e.g. a
  ScriptClip switching between a TDecimate and a ChangeFPS branch of one source (regression of 3.7.6, r5024 still
  slow after a few switches); Prefetch right after such a source prefetches again (r5024: 8x slower than 3.7.6).
  Details: "Frame cache sizing", "Prefetch" and the bugfixes below.
- Subtitle, Text and other in-place filters on 4:2:0/4:2:2/4:1:1 no longer copy the whole frame on every frame
  (regression of 3.7.6): a cache that is never hit shrinks to 0. Three Subtitles on 1080p YV12: 3.7.5 0.27 ms,
  3.7.6 0.79 ms, r5024 1.0 ms, now 0.30 ms per frame. Subtitle prepares its chroma mask rows once.
- DeleteFrame with a repeated frame number deletes all the listed frames; DeleteFrame, DuplicateFrame: a frame
  number outside the clip is ignored (it deleted/duplicated the last or first frame).
- Expr, C path (aarch64 before the NEON JIT, opt=1, asin/acos/atan): "pow 3" at the deepest point of an
  expression wrote past the evaluation stack (crash or memory corruption), existed since 2017.

20261123 3.7.6.r5024 (pre 3.7.7)
--------------------------------
TL;DR, the most important changes since 3.7.6 (details: "3.7.7 development" below):
- Frame cache and Prefetch: AvsPmod bookmarks are cached again (regression of 3.7.6), stepping back after playing
  no longer eats memory (#379), Prefetch follows any constant step (SelectEven, playing backward), random seeking
  is quicker.
- Non-ASCII names on a non-UTF-8 code page work again: autoload of .avsi files (#462), LoadPlugin from a folder like
  C:\Videók\ (regressions of 3.7.6); ScriptDir/ScriptName were cut on CJK and UTF-8 code pages.
- Crash fixes: conversions to 32 bit float (AVX2) on narrow clips, closing a script with Prefetch, YUVA to RGB on
  aarch64, LoadPlugin(""), Histogram "audiolevels", and more.
- Output changes (by design): chroma mask kernels of Overlay, Layer, Subtitle and Text on subsampled formats;
  32 bit float limited range levels and rounding now match ConvertBits; YUV <-> RGB to float is always calculated
  in float.
- Same output on every CPU: several C vs SIMD vs NEON differences and random (unset) planes fixed.
- NaN or infinite float parameters of the built-in filters are an error now.
- New: _Range frame property (H.273 numbers, _ColorRange is its alias), AudioStats, ListAutoloadedFunctions.
- Plugin authors: Linux/macOS core exports only the C API now, use AVS_PLUGIN_EXPORT with -fvisibility=hidden;
  the C API loader moved from the installed headers to the FilterSDK/c_loader samples.
- Windows packages: the default build is for Windows 10 and later, Windows 7 has its own _win7 installer; the XP
  installer installs its VC++ redistributable now (it never did); no DevIL.dll in the system folder any more.

3.7.7 development (r5024 and later): additions, changes, bugfixes
-----------------------------------------------------------------
Every change of the 3.7.7 pre-releases in detail, in one place (the short lists above say which build has what).

Additions, changes:
- ConvertToXXX, YUV to RGB and RGB to YUV: two-part matrix string "[matrixname][:range]=>matrixname:range",
  source => target. Gives the range of both sides in one call; before, the range of the RGB side came only from
  the frame property (source) or from "same" (target).
    ConvertToPlanarRGB("709:f=>rgb:l")        full YUV to limited RGB, rounded once
                                              (before: "709:f", then ConvertBits(8, fulls=true, fulld=false))
    ConvertToYUV444(matrix="rgb:l=>709:l")    limited RGB source without a frame property
                                              (before: propSet("_ColorRange", 1) first)
    ConvertToRGB32("=>rgb:l")                 matrix and range of the source from the frame properties
  - Left side: what is not written is auto (the frame property, then the default). A written matrix or range wins
    over the frame property. Right side: name and range are always needed; "same" copies the range of the left side,
    "auto" is the default of the format.
  - The sides must match the clip and the target ("rgb" for RGB). The old-style names (Rec709, PC.709, Average) are not
    accepted here: they describe the range of both sides, Average is not a standard matrix.
  - Error where there is no matrix conversion: RGB to RGB, Greyscale, Histogram. The converters ignored such a string
    there. A matrix without "=>" is still ignored where it has no use (YUV to YUV, RGB to RGB).
  - Strings without "=>" work as before.
  Rules, examples and errors:
  https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/convert.html#matrix-two-part-form
- ConvertToXXX, YUV to YUV: matrix and range conversion with the two-part matrix string, "601:l=>709:l", in one step.
  Does the job of the old ColorMatrix plugin, and replaces
    ConvertToPlanarRGB(matrix="601:l", bits=32).ConvertToYUV444(matrix="709:l", bits=8)
  Without bits=32 the two calls lose the values outside of 0..255 in RGB; the one step conversion has no RGB clip.
  - Only the matrix (and range) changes, not the primaries and transfer: acceptable for 601 <-> 709 (CIEDE2000 up to
    about 2), not recommended for 2020 (709 shown as 2020: up to 12, greens, cyans and skin tones). A real conversion
    needs linear RGB, e.g. avsresize.
  - Before, the matrix string was ignored there, and still is without "=>".
  - The source matrix must be known: written, or from _Matrix. Rec.601 is not assumed.
  - 8-16 bit and float, "bits" and "quality" as in YUV <-> RGB. SSE2, AVX2 and NEON code. Subsampled formats go through
    4:4:4. The same matrix on both sides or a Y clip: only the range changes, as with ConvertBits, no 4:4:4.
  - _Matrix and _Range are set, _Primaries and _Transfer are left as they are.
  https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/convert.html#matrix-yuv-to-yuv
- Expr, x64, AVX-512 (F, CD, BW, DQ, VL: SetMaxCPU level avx512base): the JIT code uses zmm registers, 16 pixels per
  register (1 or 2 registers per stack element as the AVX2 single/dual mode), 32 vector registers. The AVX2
  generator is generic in the register width. Comparisons, logic operators, ?:, sgn and the masks in exp, log,
  pow, tan, atan2 and % use opmask registers directly (compare into k, zero-masked 1.0, masked add, vblendmps:
  shorter code, same results); 8 and 16 bit pixels are loaded with vpmovzxbd/vpmovzxwd and stored with the
  saturating vpmovusdb/vpmovusdw, the last group of a row is masked with an opmask. SetMaxCPU("avx2") gives the AVX2
  code. Output identical to the AVX2 code (JIT test corpus, 3183 cases, all modes).
  i7-11700, 1920x1080, ms per frame, AVX2 -> AVX-512:
    17 live values (x 1 + x 2 + ... x 17 + + ...)   Y8 5.3 -> 2.3    Y32 2.65 -> 1.65
    sin, cos, pow, log                              Y8 8.1 -> 4.65   Y32 7.1 -> 4.5
    x y + 2 /                                       Y8 0.72 -> 0.45  Y32 1.61 -> 1.69 (memory bound, within noise)
    medium (mul, add, abs, max, min, div)           Y8 1.62 -> 1.0   Y32 1.60 -> 1.66 (within noise)
  Opmask use vs vector masks (zmm, same machine, ms per frame): compares/and/or/?: Y8 0.90 -> 0.63,
  xor/not 1.30 -> 0.91, sgn 0.73 -> 0.57, atan2 1.16 -> 1.06, pow/exp/log/tan 5.22 -> 4.99; Y32 memory bound,
  within noise; Dogway's ex_edge("kirsch") Y8/Y16 -14..-18%.
  Real filters, Dogway's ExTools (ms per frame, AVX2 -> AVX-512 with opmasks): ex_median 2.8 -> 1.2-1.4 (2.0-2.4x),
  ex_boxblur(2), ex_expand(2), ex_smooth() 1.6-2.0 -> 1.0-1.2 for Y8/Y16 (1.55-1.7x), Y32 1.1-1.25x,
  ex_edge sobel/kirsch 1.35-1.55x, ex_bilateral 14 -> 10 (1.35-1.45x). Relative pixels (5x5 box, 3x3 Sobel) in
  every border mode (:c :m :r :k :w): 1.25-1.75x, the modes within a few % of each other.
  jitasm: EVEX encoding (xmm/ymm/zmm 0..31, opmask registers k0..k7, {k}{z} masking), zmm register allocation and
  32 vector registers; checked against ml64 (helper/expr_jit_check/evex_test, 4023 instruction forms).
- Expr, aarch64 (Linux, Windows on ARM64, macOS): NEON JIT, generated by an own A64 instruction emitter
  (no external code generator library; encodings from Arm's A64 ISA XML, every instruction form checked byte for
  byte against the llvm-mingw and GNU assemblers: helper/expr_jit_check/a64enc_test). Executable memory is written, then switched to
  read+execute (W^X), the page size is taken from the system (the Raspberry Pi 5 kernel uses 16 KB pages).
  macOS (Apple silicon): a MAP_JIT region, writing switched per thread with pthread_jit_write_protect_np; a host
  under the hardened runtime needs the allow-jit entitlement, else the C path is used. Tested on GitHub's
  macOS 15 runners (Apple silicon): JIT and C give the same frames (8 bit, 16 bit, float, relative pixels).
  Everything the x86 JIT does: every input and output format (8-16 bit, float, mixed inputs, other output format,
  scale_inputs, clamp_float), arithmetic, compares, logic, ?:, clip, sgn, rounding, variables, frame properties,
  sx/sy, frameno/time/width/height, relative pixels in every border mode at any offset (no C fallback for far
  mirror/wrap offsets), the LUT mode, exp, log, pow, sin, cos, tan, atan2 and %. Two 128 bit registers (8 pixels)
  per stack element, one with optSingleMode=true, or automatically when an expression needs more than the 32
  registers; asin, acos, atan and the half float formats stay on the C path, as on x86. opt=1 or
  SetMaxCPU("none") gives the C code.
  Output: the same as the aarch64 C code for everything but the math functions; exp, log, pow, sin, cos, tan, atan2
  and % give exactly the bits of the x86 AVX2 JIT (ported instruction by instruction, FMA only where x86 uses it),
  also for NaN, infinity and zero. Checked on the Raspberry Pi 5 (GCC 14, Clang 19): 34166 comparisons with the C
  path (math within 3.3e-5 of libm), 1196 math case hashes equal to x86 AVX2.
  Windows on ARM64 (llvm-mingw build, Windows 11 26H2 under QEMU): the same 1196 hashes equal to x86 AVX2, the
  1686 hashes of all test expressions equal to the Raspberry Pi 5 (but asin, which is C on both, from a different
  C library), the relative pixel comparisons with C without a difference.
  Relative pixels: one inside-the-row test per pixel group; an 8/16 bit source row read at several offsets is
  loaded and converted once per group, the offsets are taken from it with ext (shared source rows).
  Raspberry Pi 5, 1920x1080, one thread, ms per frame, C -> NEON:
    x y + 2 / (Y8)                         11.8 -> 3.4
    compares, ?: (Y8)                      21.5 -> 4.3
    pow (Y8)                               37.3 -> 21.1
    sin + cos (Y8)                         66.0 -> 12.6
    atan2 (Y8)                             62.5 -> 9.8
    5x5 box, every border mode, Y8         268-335 -> 11.7-12.7
    5x5 box, every border mode, Y32        244-316 -> 8.6-11.9
    3x3 Sobel, every border mode, Y8/Y32   142-188 -> 5.4-9.1
    Dogway's ExTools ex_bilateral          ~990 -> 73-81
    ex_kirsch, ex_median                   260-383 -> 11.4-18.2
    ex_boxblur, ex_expand, ex_smooth       108-141 -> 5.6-10.0
  All 55 scripts of the x86 benchmark set got NEON code on every plane.
- Expr: new int parameter "opt", the highest code path the JIT may use, for tests and speed comparisons. The
  numbering is the one of MaskTools2's opt, with AVX-512 added:
    0  auto, the best code for the CPU (default)
    1  C, no JIT (optVectorC chooses the C variant)
    2  SSE2 JIT code; round, floor, ceil, trunc need SSE4.1, such an expression runs in C
    3  SSE2 JIT code with SSE4.1 instructions
    4  AVX: the same as 3, Expr has no AVX-only code
    5  AVX2 JIT code (the same as SetMaxCPU("avx2") for this filter)
    6  AVX-512 JIT code (zmm)
  aarch64: 1 is C, any other value the NEON JIT. It can only lower the level: the CPU and SetMaxCPU stay the limit.
  Other values are an error.
  It replaces the bool debug parameters optAvx2 and optSSE2, which are removed (naming them is an error now):
  optSSE2=false -> opt=1, optAvx2=false -> opt=3. A scan of 1131 scripts of a large plugin and script collection
  found neither of them named, nor used by position (after the string parameters a positional value only
  gets through after Undefined()). optSingleMode and optVectorC stay.
  Checked: the 3183 x 7 case Expr corpus gives the same output with opt as with the old switches.
- Arrays: indexed assignment of elements, and element reads and the ArraySet family without whole-array copies.
  New syntax:
    a[12] = 3                    same as a = ArraySet(a, 3, 12)
    a[1, 2] = 3, a[1][2] = 3     same as a = ArraySet(a, 3, 1, 2)
    d["key"] = 3                 same as d = ArraySet(d, 3, "key"): replace the pair, or append ["key", 3]
    s["ch", "FR", "peak"] = 0.5  string keys and integer indexes mixed, one per level; a missing key at an
                                 earlier level is an error
    a[] = 3, a[1][] = 3          append, same as a = ArrayAdd(a, 3) and a = ArrayAdd(a, 3, 1)
    global g[0] = 3              same as global g = ArraySet(g, 3, 0)
  An integer index out of range is an error. The right side is evaluated first, then the indexes, then the
  variable is changed, so a[0] = a and a[2, 3] = a[3] work (the right side is a copy). Inside a function a
  variable that exists only globally is copied to a local one, as a = ArraySet(a, ...) does.
  ArrayGet: new signature with mixed integer indexes and string keys, one per level: s["ch", "FR"] is the same
  as s["ch"]["FR"] (before: "Invalid arguments to function 'ArrayGet'"); a missing key at the last level gives
  Undefined, at an earlier level it is an error. ArrayGet walks the levels by reference, it copies the result only.
  Speed: arrays are values (deep copied on every copy), and before, reading a[i] copied the whole array (the
  variable reference) before ArrayGet picked the element; a = ArraySet(a, v, i) copied it about four times. Loops
  over arrays were quadratic, which hurts most in per-frame ScriptClip scripts. Now:
  - a[i], a[i, j], d["key"] read from a variable copy the element only.
  - a[i] = v and the other forms above change the stored array in place.
  - a = ArraySet(a, ...), a = ArrayAdd(a, ...), a = ArrayIns(a, ...), a = ArrayDel(a, ...) (also a = a.ArraySet(...)
    and global g = ArraySet(g, ...)), with the same variable on both sides, are done in place as well when the
    arguments fit the built-in function and the variable is in the scope the result is stored to; otherwise
    the original call runs (same result and error messages as before). Add, insert and delete reallocate one
    level and move its elements instead of copying them.
  - ArraySize(a) and ArraySort(a) of a variable (also a.ArraySize()) read the stored array: ArraySize copies
    nothing, ArraySort only its result. Passing an array to a built-in function copied it 9 times (the variable
    read, the argument list, Invoke, see "Function calls" below), so even ArraySize was O(n):
    while (i < ArraySize(a)) over 10000 elements spent about 7 s in ArraySize alone.
    a = ArraySort(a) (also global g = ArraySort(g)) sorts the stored array in place: the elements are moved to their places, nothing is copied. The order is the one of ArraySort (same
    code, ArraySortOrder); mixed types, a non-array or a non-variable run the original call (same messages).
  The stored array has no other owner (every copy is a deep copy), so the in-place change is visible only through
  the variable; global variables are changed under the variable table lock (ScriptClip under Prefetch).
  A plugin or script function named ArrayGet, ArraySet, ArrayAdd, ArrayIns, ArrayDel, ArraySize or ArraySort, or a
  function value in a variable of that name, turns the in-place path off for that name: the original call runs.
  One difference: a = ArraySet(a, f(), i) read a before calling f(), now after; it matters only if f() changes a.
  x64 MSVC, per operation, before -> now (us = microseconds; a before-value grows with the array size, as the
  whole array was copied; append: the average while the array grows from 0 to n):
                                       n = 10          n = 100         n = 1000         n = 10000
    y = a[i]                           5.4 -> 0.18 us   14 -> 0.18 us    95 -> 0.18 us   940 -> 0.5 us
    a = ArraySet(a, v, i) / a[i] = v   6.1 -> 0.2 us    20 -> 0.2 us    157 -> 0.2 us   1600 -> below 2 us
    a = ArrayAdd(a, v) / a[] = v       5.3 -> 0.23 us   13 -> 0.6 us     80 -> 3.5 us    880 -> 30 us
    d = ArraySet(d, v, "key"), n keys   18 -> 1.5 us   134 -> 5.6 us   1280 -> 51 us     (linear key search remains)
    ArraySize(a)                       4.2 -> 0.16 us   15 -> 0.2 us     65 -> <1 us     720 -> <1 us
    b = ArraySort(a), shuffled ints    5.1 -> 0.8 us    23 -> 8 us      165 -> 87 us    2500 -> 1700 us
    a = ArraySort(a), shuffled ints    5.0 -> 0.4 us    20 -> 4.4 us    175 -> 63 us    2400 -> 1350 us
    a = ArraySet(a, v, i, j, k), 100x10x10 elements: 2.7 ms -> 0.4 us
  So a loop over 1000 elements reading and setting each one took about 0.25 s before, now 0.4 ms. What remains of
  ArraySort is the sort itself.
  Function calls (r5112): passing an array to a function copied it many times. Whole-array copies per call, counted
  in a core with a copy counter: b = a 5; a built-in function, e.g. IsArray(a), 9; b = ArrayAdd(a, v) 18; a script
  function f(a) 13; b = f(a) when f returns its parameter 24; f(a, a) 27; a script function calling another
  one with it 26. Where they came from: the variable table stored a value with up to three copies (a pair, the map
  node, then an assignment once more); every temporary was copied, AVSValue had no move; Invoke copied the
  arguments into the flattened list, into the matched list, and once more into a temporary that was thrown away
  (shrink_to_fit of a copy); the filter constructor copied them for the call, and the call copied them again into
  the by-value args parameter; a script function stored its parameters with SetVar (copy + the three above).
  Now AVSValue has a move constructor and move assignment in the core-only part of avisynth.h (BUILDING_AVSCORE,
  no layout or interface change; plugins and the C API copy through AVS_Linkage as before), and the core moves:
  - the result of an expression into a variable (assignments, script function parameters),
  - the arguments of a script call through Invoke (given back when no function matches, or copied back when a
    retry with the implicit last can still follow, as for Animate),
  - a script function's arguments into its parameters (its constructor is called once),
  - the arguments into the by-value args parameter of the function, the result out of it, and a return value
    out of the return statement,
  - the elements of ArrayAdd, ArrayIns, ArraySet and ArrayDel into their result (b = ArrayAdd(a, v)).
  Copies now: b = a 1, a script function f(a) 1, b = f(a) returning its parameter 2 (return x reads x), a
  built-in or plugin function 2 (the filter keeps its arguments: MT_MULTI_INSTANCE may create it again), f(a, a) 2.
  Functions, plugins included, receive the same values, arrays assembled from comma lists (c+, i*, .*) as well;
  the caller's array stays unchanged. Clip arguments get fewer AddRef/Release round trips the same way.
  Per call, before -> now (x64 MSVC):
                                       n = 10           n = 100          n = 1000
    b = a                              0.52 -> 0.18 us   3.5 -> 0.9 us     32 -> 9 us
    IsArray(a)                          4.5 -> 3.5 us     14 -> 4.9 us     76 -> 21 us
    f(a), function f(val x) {return 0}  5.9 -> 4.9 us     18 -> 4.9 us    119 -> 15 us
    b = f(a), f returns its parameter   7.5 -> 4.9 us     31 -> 5.8 us    198 -> 23 us
    b = ArrayAdd(a, 1)                  6.6 -> 4.4 us     22 -> 7.9 us    161 -> 38 us
  A call itself costs about 5 us: with 10 elements an array argument makes a call 15-35% quicker, from about
  100 elements on its cost no longer grows with the array size.
  Arrays of more than 32767 elements (r5114): an array level can have up to 2147483646 elements (memory
  permitting: 16 bytes per element on 64 bit, 8 bytes on 32 bit, where long and double are stored behind a
  pointer); the "array size limit (32767) is reached" errors of a[] = v, ArrayAdd,
  ArrayIns and ArraySet are gone. The size member of AVSValue / AVS_Value is a 16 bit short, and the layout
  cannot change (plugins hold values by value; 32 bit builds have no spare bytes), so:
  - up to 32767 elements nothing changes: type 'a', array_size is the size;
  - more: type 'A', array_size 32767, the size is an int in a header element in front of the elements, in
    storage the core allocated. Only 'A' values are read there, and only the core makes them: an array a C
    plugin builds in its own memory (avs_new_value_array) is never read outside its buffer.
  The interface reports 'A' as an array: IsArray, ArraySize, GetType (VALUE_TYPE_ARRAY), operator[] and copying
  in C++ (through AVS_Linkage, so C++ plugins handle large arrays without a rebuild); avs_val_is_array,
  avs_get_array_size, avs_get_array_elt, avs_val_get_type in C (V11). Code that reads the fields directly (the
  inline avs_is_array and avs_array_size, a cast of the C++ object) sees no array. A plugin that works with
  arrays uses the API functions. avs_get_array_elt (API) tested the type field itself, it sees 'A' now.
  Plugins built for an older interface (AviSynth 2.5, C before V11) read arrays only through the fields: an
  array of more than 32767 elements passed to them is an error ("An array of more than 32767 elements cannot
  be passed to a plugin built for an older interface"), as an argument, an Invoke result or a GetVar value,
  where the core already narrows long and double for them. Invoke25 uses the same conversion now, and the C
  avs_get_var_try catches the error (before: no try, an error from the core went through the C boundary).
  Before 3.7.4 (V11) the C interface had no deep copied arrays at all: avs_copy_value copied the struct only,
  avs_release_value did not free arrays, and there were no API getters.
- UTF-8 scripts with BOM: a script file or text that starts with a UTF-8 BOM (EF BB BF) is a UTF-8 script.
  Before, Import refused it on Windows ("UTF-8 source files with BOM are not supported, re-save script with ANSI
  or UTF8 w/o BOM encoding!"); on Linux/macOS, and in Eval on every OS, the BOM was a syntax error (non-ASCII byte
  0xEF). Now:
  - Import and Eval accept the BOM (only at the very start of the text) and skip it. This also covers a host that
    passes the script text to Eval (C++ Invoke, C avs_invoke): a script editor can put a BOM in front of the UTF-8
    text instead of converting it to ANSI, where characters outside the code page are lost.
  - In a UTF-8 script, a call of a function with an optional bool "utf8" parameter that the script did not pass
    gets utf8=true. Core: Import, Exist, LoadPlugin (LoadCPlugin, Load_Stdcall_Plugin), AviSource, AVIFileSource,
    OpenDMLSource, SegmentedAVISource, WAVSource, MessageClip, Subtitle, Text, AddAutoloadDir, ListAutoloadDirs,
    ListAutoloadedFunctions, DumpFilterGraph; plugins that declare one (DirectShowSource, ffms2, VSFilterMod; for
    them it means the same: the file name or text is UTF-8), and script functions with a bool "utf8" parameter.
    An explicit utf8=false wins.
  - ScriptName(), ScriptFile(), ScriptDir() return the UTF-8 form there (as ScriptNameUtf8() etc.), so
    ScriptDir() + "clip.avi" stays one encoding.
  - The flag belongs to the text where a call is written: functions defined in a UTF-8 .avsi keep it wherever they
    are called from. Text evaluated from a UTF-8 script inherits it: Eval("..."), Assert("..."), and ScriptClip,
    FrameEvaluate, ConditionalFilter, ConditionalSelect and WriteFile expressions, also at frame time and under
    Prefetch (the filters store the flag; MT_MULTI_INSTANCE copies get it as well). A plugin that wraps a core
    filter through env->Invoke (GRunT's ScriptClip) passes it on. Import: each file is decided by its own BOM.
  - A plugin function called from a UTF-8 script that calls another function through env->Invoke passes the
    utf8=true on: the called function's unfilled "utf8" parameter gets true as well. Example: GRunT (often in
    plugins64+) replaces WriteFile; a plain WriteFile(...) call with implicit last finds GRunT's, which calls the
    core WriteFile with the script's file name. Hosts calling from outside a script get no injection.
  - New "utf8" parameter (last parameter, default false: unchanged for existing scripts) for every core function
    and bundled plugin that takes a file or folder name and had none: WriteFile, WriteFileIf, WriteFileStart,
    WriteFileEnd, ConditionalReader, Compare (logfile), SetLogParams, SetWorkingDir, ImageWriter, ImageReader,
    ImageSource, ImageSourceAnim, SuperEQ (preset file), LoadVirtualdubPlugin. The name is UTF-8 (Windows: the
    wide API: GetFullPathNameW, _wfopen, SetCurrentDirectoryW, LoadLibraryW). True by default in a UTF-8 script,
    so WriteFile(ScriptDir() + "log.txt", ...) works there for any folder name; before, a BOM script failed there
    even with a folder name inside the code page, as ScriptDir() is UTF-8 in it. DirectShowSource applies its
    existing utf8 to the logfile name too. The file content is not converted: WriteFile writes the string bytes,
    ConditionalReader reads them back the same way. ConditionalReader skips a UTF-8 BOM at the start of its file
    (an editor may save one; before: "Type was not defined").
    ImageSeq: DevIL takes ANSI names only (ILstring is char). A UTF-8 name that the code page holds is converted
    and goes the old way; otherwise ImageSeq reads the file and gives it to DevIL in memory (ilLoadL, type from the
    extension, else from the content), or DevIL saves to memory (ilSaveL) and ImageSeq writes the file; no FILE*
    crosses into DevIL.dll. Types h, pal and mng cannot be saved this way. The internal EBMP reader/writer opens
    wide names directly. Messages on the frame (info=true) use ApplyMessageEx with utf8 (interface V12 cores).
    Checked: no other core function or bundled plugin opens a name given by the script with an ANSI API.
    Error messages: the file name in them is UTF-8, also when it was given in ANSI (utf8=false: converted), as Import
    and AviSource did already: WriteFile, ConditionalReader, SetLogParams, ImageSeq (also the info=true texts on the
    frame: ApplyMessageEx with utf8 on interface V12 cores, else converted to ANSI), LoadVirtualdubPlugin, and
    DirectShowSource (file, GRF and logfile names; its ANSI system error text is converted too). Before, an ANSI
    name went into the message as it was.
    VFAPIFilter (LoadVFAPIPlugin) is not built and was left as it is.
  - Scripts without BOM: unchanged (Windows: strings are ANSI unless a function gets utf8=true). Linux/macOS: only
    the BOM is new, everything is UTF-8 there already.
  - Import refuses UTF-16 and UTF-32 files with a clear message on every OS (Linux/macOS: before, a syntax error;
    UTF-32 BE: before, an empty script, silently).
  Strings stay byte strings (StrLen etc. count bytes). Plugins without a utf8 parameter get the UTF-8 bytes; on
  Windows those that read names as ANSI fail with non-ASCII characters, as with a UTF-8 script without BOM.
  Tested on Windows (code page 1250, CJK folder and file names) through the C API (Import, Eval,
  nested Eval/Assert, per-file Import both ways, ScriptDir, bare function names, AddAutoloadDir/ListAutoloadDirs,
  ScriptClip with and without Prefetch with GRunT loaded, FrameEvaluate, ConditionalSelect, WriteFile,
  Subtitle text, script function utf8 parameter, explicit utf8=false, error line after the BOM, BOM in the middle,
  UTF-16/32 files; WriteFile/WriteFileStart/WriteFileEnd to a CJK path and ConditionalReader reading it back,
  WriteFile(ScriptDir() + name) in a CJK and in a code page folder, with and without BOM, through GRunT's
  WriteFile; ConditionalReader file with BOM): 41 cases. utf8 parameters (BOM script, CJK and code page folder,
  and without BOM as before): ImageWriter png/ebmp/jpg/raw, ImageSource png/ebmp/jpg back (pixel values checked),
  static image, missing file message, SetLogParams + LogMsg, SetWorkingDir + relative Exist, Compare logfile,
  SuperEQ preset (applied: about 10x quieter), LoadVirtualdubPlugin opening the module, DirectShowSource logfile:
  50 cases. Linux x64 (WSL, GCC): BOM Eval/Import, UTF-16 error, error line; ImageSeq compiles with MSVC, MinGW
  GCC, llvm-mingw clang and Linux GCC.
  Docs: https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/syntax/syntax.html#syntax-script-encoding
- Expr JIT internals: the single and dual register code paths (SSE2, AVX2) are one lane generic code; the last pixel
  group of a row is right-aligned (overlapping the previous one) instead of a masked partial group; unaligned input
  and output access. JIT output identical.
- Frame properties: _Range is added, the number follows ITU-T H.273, as in VapourSynth: 1 is full, 0 is limited.
  _ColorRange stays reserved and it is its older name with 0 and 1 swapped: the two are one property, the frame holds it
  as _Range. All env->propXXX (C and C++ API) and the script functions map the name, integers are swapped when used as
  _ColorRange. Any other integer is the same, a value of another type is stored as it is under _Range. Core filters use _Range.
  Key lists (propNumKeys, propGetKeyByIndex) give _Range only, propGetAll and propShow give both.
- 32 bit float: limited range levels are calculated at one place, core/limited_range_float.h, used by
  get_bits_conv_constants as well. New y8tof (limited luma) and y8diff_tof (limited luma difference); uv8tof uses the
  same chroma span; c8tof is for full range only (RGB, alpha). Literals like 235/255.0f are gone from Tweak, MaskHS,
  Levels, Limiter, Histogram, Expr (ymin, ymax, cmin, cmax), ColorYUV coring, Text, AddBorders, BlankClip, Subtract,
  YToUV, CombinePlanes. Values may move by a rounding step, the limits are now the same as ConvertBits gives for that
  level. Integer formats and full range conversions are not touched.
- Overlay, Layer, Subtitle, Text: chroma mask (and text chroma) kernels are low-pass filters, no point samples.
  Per axis: 2:1 centred [1 1]; 2:1 co-sited [1 2 1]; 4:1 centred (triangle) [1 3 5 7 7 5 3 1]/32, luma offsets
  -2..5; 4:1 co-sited (tent) [1 2 3 4 3 2 1]/16, offsets -3..3.
  Kernels: 4:2:0 top_left 3x3 (was: point); 4:2:2 top_left = left (was: point); 4:4:0 top, top_left [1 2 1] (was:
  point); 4:1:1 center 8-tap triangle (was: box), left/top_left/bottom_left/dv 7-tap tent (was: point);
  4:1:0 center/top/bottom 8x8 triangle (was: box; top: point), left/bottom_left/dv 7x8 (new; was: point), top_left
  7x7 tent (was: point).
  Mask edges are clamped: the first and last luma row and column are repeated. The row preparation has SSE4.1 (also
  used by AVX2) and NEON versions, bit-identical to C also in float: fixed addition order of box sums.
  Output changes for these placements.
- Text, Subtitle(gdi=false): chroma is rendered by one common function for all subsampled formats incl. YUY2, with
  the same kernels. Luma positions outside the frame are clamped. Chroma samples whose kernel reaches the text are
  drawn, also beside its chroma blocks; with fading only the background part inside the text rectangle is faded.
  The safety columns of the text bitmap are gone.
- Subtitle(gdi=true): the chroma processing range has a one chroma block margin, for the same reason.

- New ListAutoloadedFunctions(utf8): the names of the functions of the autoloaded plugins, one per line, exactly as
  registered (spaces kept), both the plain and the canonical "<plugin file name>_<function>" names.
  Why: $PluginFunctions$ is one string with the names separated by spaces, so a canonical name containing a space
  (plugin DLL/.so file name with a space, e.g. "TimeStretch 泳装 ű.dll") could not be held in it: the space split it
  into two entries. $PluginFunctions$ now writes such spaces as _ (see the fix below): one entry per name again, but
  not the exact name, a script cannot call it in that form. ListAutoloadedFunctions gives the exact names; use
  $Plugin!<name>!Param$ for the parameters of each name. The autoload must have run (AutoloadPlugins()).
- New $Plugin!<name>!Params$ global variable, for hosts (AvsPmod calltips): the parameter strings of every overload
  of a built-in or plugin function (plain and canonical "<plugin file name>_<function>" names), one per line, in
  registration order. A parameter string already listed is not repeated; an overload without parameters is an
  empty line. $Plugin!<name>!Param$ holds only the last registered overload and is unchanged (compatibility).
  32 built-in functions have more than one overload, e.g. propSet: "csn[mode]i", "csi[mode]i", "csf[mode]i",
  "css[mode]i", "csa", "csc[mode]i"; $Plugin!propSet!Param$ is only "csc[mode]i", the clip value variant.
  The main form of these built-ins is now registered last, so it is the last line of !Params$ and the value of
  !Param$: AssumeFPS, ChangeFPS, ConvertFPS (ci[]i), AlignedSplice, UnalignedSplice (cc+), MergeChroma, MergeLuma
  ([weight]f, not the legacy name), Assert (b[message]s), ArraySet, ArrayDel (index form), SetFilterProp (ss.[mode]i).
  No call picks another overload: these overloads never match the same arguments. Trim and AudioTrim stay as they
  are, their order is the overload resolution (Trim(c, 0, 10) matches the end= and length= forms too).
- New AudioStats(clip, float "threshold", bool "per_channel"): reads the audio once, returns its levels as a
  dictionary-style array at script load time: min, max, peak, peak_db, peak_sample, rms, rms_db, mean, clipped,
  loose_peak, loose_peak_db; per_channel=true adds "channels", keyed by the channel mask names (FL, FC, LFE...) or
  "0", "1"... Normalize uses the same peak search.
- SSRC (Shibatch plugin): output history, one GetAudio at a time.
  SSRC keeps its stream position between calls, so a request that goes back restarted the resampler with a one
  second preroll. With two readers at different positions, e.g. the host reading the audio while an audio
  visualizer (UltraVisMT) requests the audio of each frame in GetFrame under Prefetch, every request went back.
  Without an MT mode SSRC was MT_MULTI_INSTANCE: up to one instance per Prefetch thread, each with its own state.
  Now SSRC runs one GetAudio at a time (a lock of its own around GetAudio, reported as MT_NICE_FILTER, so the
  video before SSRC is not serialized under Prefetch) and keeps the last 4 seconds of output (target_rate x 4 sample frames, e.g.
  1 MB for stereo 32 kHz) in a ring buffer: a request behind the current position, but inside the history, is
  copied from it, only the part after the current position is resampled. The first second of a new resampler
  (warm-up) is not stored. Requests further back still restart (on an aligned sample, see the bugfix).
  DelayAudio-SSRC(32000)-UltraVisMT-Prefetch(8), 1280x720, host reading the audio, 3000 frames:
    before (MT_MULTI_INSTANCE, restarts):  18.5 s, host audio differs from a sequential read in 22% of bytes
    MT_SERIALIZED without history:          44.2 s (a restart on every request)
    now (one GetAudio at a time + history): 13.5 s, host audio bit-identical to a sequential read
  (measured with MT_SERIALIZED; the own GetAudio lock gives the same time in this test, 74-79 s vs 74-76 s for a
  full length play.exe run, and the same audio, while the video before SSRC is no longer serialized:
  1280x720 Expr chain before SSRC, Prefetch(8): 7.0-9.8 -> 1.8 ms per frame; SuperEQ 9.0-10.5 -> 1.8-1.9,
  TimeStretch 8.6-9.9 -> 1.7-1.8).
  Sequential output is unchanged.
- SuperEQ (Shibatch plugin): the same output history (4 seconds) and GetAudio lock as SSRC, shared code in
  plugins/common/audio_history.h. Requests are split into one-second pieces (int sample counts), an error in the
  source audio makes it restart on the next request. Same test as for SSRC, SuperEQ instead of SSRC, 3000 frames:
    before: 80.5 s (a restart on nearly every request), host audio differs in 75% of the bytes
    now:    12.7 s, host audio bit-identical to a sequential read
- TimeStretch: the same output history (4 seconds) and GetAudio lock as SSRC; requests are split into pieces of 8192
  samples (int sample counts), an error in the source audio makes it restart on the next request. A restart
  (seek) is still not sample-exact, as before (SoundTouch starts over from an approximate input position).
  Same test with TimeStretch(tempo=110) instead of SSRC, 3000 frames:
    before: 14.3 s, host audio differs from a sequential read in 94% of the bytes (a restart on nearly every
            request, and every restart starts SoundTouch over)
    now:    13.0 s, host audio bit-identical to a sequential read
- Frame cache sizing (LruCache.h), new algorithm. Every cache starts empty and sizes itself:
  - Evicted frame numbers are remembered in a ghost list (hashed, max(1024, 4 x capacity) entries) with how many
    times each was evicted.
  - A request for a frame evicted at least once adds one slot, but at most 32 in a row ("unproven" growth).
  - A request for a frame evicted at least twice proves steady reuse and resets that budget, so a cycle (bookmarks
    visited in turn, a range played in a loop, random access in a range) is cached as a whole. Steady means that
    the cache is catching up with the frame or is close to it. The gap is the number of slots the frame lacked
    (the slots it would have needed to be a hit, minus the capacity):
    - catching up: the gap is not larger than the last time the frame came back (tolerance 1/8, at least 16).
      In a cycle of any length the gap shrinks as the cache grows. The distance itself is no measure: a frame
      coming back from the ghost list always comes from beyond the capacity, so its distance grows with the cache.
    - close: the gap is at most twice the capacity, the cycle fits in three times the cache; a short cycle is
      proven at its first repeat.
    A range played again from the start, each time further (play to 10 s, back to the start, to 15 s, 20 s,
    25 s), runs ahead of the cache: its gap grows (about 270, 400, 550 slots) and stays far above the capacity,
    so the cache stops after 32 slots. Counting every frame evicted twice as proof made one cache grow to the
    whole SetMemoryMax budget for it (doom9 p=2053614, ColorBarsHD with 1080p/4K resizes and Prefetch(4):
    a 607-slot 1080p cache, 3.8 GB) and, kept by the shrink floor below, hold it while the script was open,
    without any hit after the range outgrew it. Now 600-950 MB (3.7.5 490 MB). A 400-frame loop played over
    and over is still cached from its 4th round, the cache test cases (#270, #379, bookmarks, read-ahead,
    scrub, Prefetch, ScriptClip branches) are unchanged; random seeking (150 jumps of 1-30 s) the same.
    Played a few rounds further (to 30, 35, 40 s, doom9 p=2053630) a cache with small frames catches up with the
    range all the same: the 720p cache right after ColorBarsHD+Subtitle grew to 1200 slots, 3.5 GB of the 4 GB
    limit, with hits but at the same speed (its frames are the cheapest to make again; the six resizes above it
    run anyway). So a cycle longer than 64 frames is started only if the cache can reserve the memory of all of it,
    and all reservations together may take half of SetMemoryMax: 0.5 GB to the end (3.7.5 452 MB). Two branches,
    each with a cache that could afford the cycle, cannot take a half each, and do not stop half-way with two loops
    that are never hit. A loop whose end is moved out a few frames each time stops at the half as well. Up to 64
    frames is a working window (temporal radius, read-ahead of a player, Prefetch): it may take the whole limit, as
    8K frames need it.
  - A hit in a slot added by that unproven growth proves the slot: frames that come back only once, but always at
    the same short distance, are kept. Example: two filters reading the same source a few frames apart, like
    TDecimate's read-ahead and a ChangeFPS in another ScriptClip branch.
  - Patterns whose frames come back only once, at a growing distance, stop after 32 slots: stepping back after
    playing (#379), Bob/Merge mixes (#270). Their added slots are never hit.
  - Shrink: over a window of max(64, 4 x capacity) misses the deepest hit position is noted; if all hits came from
    the front (deepest + 8 < capacity), up to a quarter of the slots is given back. A window without any hit
    shrinks below that slack, down to 0. A shrink never goes below the deepest slot that has ever served a hit:
    a branch used for a few seconds keeps its slots while the other branch runs alone, for seconds or minutes, and
    does not pay the regrowth again at every switch (one recalculation per slot, a backward seek for a source
    filter). ScriptClip
    with clip2 (ChangeFPS) for 5 s after every 60 s of clip1 (TDecimate), 1080p H.264 LWLibav (doom9 p=2053179):
    the first 120 frames after each switch 18-20 ms/frame (a 1.9 s backward seek), now 4.5 ms like the rest;
    worst frame 196 -> 54 ms, memory unchanged. Slots that were only added and never hit (#270, #379, a slot
    from a frame-0 read) still go; the cache test cases (#270, #379, bookmarks, Prefetch) are unchanged.
  - When a cache grows to keep a frame, the caches below it in the same request do not grow for it. They still store
    it at their current size (CACHE_FAST_START, default), or do not store it (SetCacheMode(CACHE_OPTIMAL_SIZE)).
    From 3.6.1 to 3.7.6 CACHE_OPTIMAL_SIZE stopped the storing only after a growth and CACHE_FAST_START let the
    whole chain grow.
  The single per-frame threshold before could not tell these cases apart: "grow on the first re-request of an
  evicted frame" (up to 3.7.5) grew without limit in #270 and #379; "on the second" (3.7.6) left AvsPmod bookmarks
  and frames read again once by a second filter uncached.
  Measured with QTGMC(Preset="Fast").Prefetch(8) on a DV clip, AvsPmod access (script + RGB32 display output),
  last cycle (3.7.6 -> 3.7.7, with the Prefetch change below):
    30 bookmarks 100 frames apart, 6 cycles: 138 ms per jump, never cached -> 0 ms from the 3rd cycle, 284 MB
    10 bookmarks: 131 ms -> 0 ms from the 3rd cycle
    play 60 frames, step back, repeat (#379): 4.5 ms, 2.4 GB and still growing -> 0.06 ms from the 4th pass, 410 MB
    player reading 28 frames ahead: same speed, 3.3 GB -> 339 MB
    encoding 1000 frames: 7.7 s -> 5.6 s, 413 MB -> 301 MB
  MDegrain3 / MDegrain6 (mvtools2, +-3 / +-6 frames) on a DV clip: 30 bookmarks 369 / 728 ms per jump -> 0 ms,
  300 frames backward 25.0 / 50.4 s -> 6.5 / 12.9 s, encoding unchanged.
  (issues #270, #379; doom9 AviSynth+ thread, gispos, 3.7.6 bookmark regression)
- Prefetch: no frames are prefetched while no steady step is locked, except right after a short jump
  (0 < distance <= max(4, prefetch frames) from one of the last 4 requested frames). Before, every request
  prefetched n+1, n+2.. even after a jump to a random place: work for frames nobody asked for, which kept the
  threads busy and pushed useful frames out of the caches. Forward reading out of order (steps 1,3,1,3 of
  SelectEvery(4,0,1), or MT-like arrival) keeps its read-ahead. The same frame requested again (a second output,
  e.g. AvsPmod's display clip) does not count as a jump.
  The distance is measured from the last 4 requests, not only from the previous one, so several readers keep
  their read-ahead: Prefetch right after a source read by TDecimate and by a ChangeFPS 10 frames behind it sees
  the steps +11, -10, +11.. (never locked), but each reader moves by +1 from its own previous request.
  QTGMC: 120 random jumps 18.4 s -> 11.0 s, AvsPmod 10 bookmarks 3.3 s -> 0.5 s; encoding, playing,
  stepping unchanged. The ScriptClip TDecimate/ChangeFPS script of the bugfix below with Prefetch(4) after the
  source, 2400 frames: 3.7.6 9.6-10.1 s, now 9.8-12.4 s.

Build environment:
- Fix: CMake with a single-configuration generator (Ninja, NMake) and MSVC, clang-cl or icx-cl, without
  -DCMAKE_BUILD_TYPE: an unoptimized Debug build (/MDd /Zi /Ob0 /Od /RTC1, "-- Build type: Debug") instead of Release.
  For MSVC, project() itself sets CMAKE_BUILD_TYPE to Debug on these generators, so the "if(NOT CMAKE_BUILD_TYPE)
  -> Release" fallback added in 3.7.5 (after project()) never fired; it worked for GCC/Clang only. The default is set
  before project() now, as a cache entry (visible in CMakeCache.txt, for GCC too); multi-config generators (Visual
  Studio, Ninja Multi-Config, Xcode) are left alone. The CMake presets always gave a build type and were not affected.
- Fix: the same builds warned D9025 "overriding '/EHs' with '/EHa'" for every file: CMake's default CMAKE_CXX_FLAGS
  has /EHsc, the targets add /EHa. The Visual Studio generator merges both into one project setting and hid it.
  /EHsc is removed from CMAKE_CXX_FLAGS after project() for MSVC-like compilers; all targets (core and plugins) keep
  /EHa only. Found with the CMake build of AVSMeter, which got the same two fixes.
- Fix: Clang on Linux: CMake added "c++" (LLVM's libc++) to the linked libraries and to Libs.private of avisynth.pc for
  every Clang, but on Linux Clang compiles with GCC's libstdc++ headers. Without the libc++-dev package the link failed:
  "cannot find -lc++". CMake asks the headers now (__GLIBCXX__): "stdc++" for libstdc++, "c++" otherwise (macOS, BSD,
  llvm-mingw, or -DCMAKE_CXX_FLAGS=-stdlib=libc++ on Linux). The link line and avisynth.pc of macOS and llvm-mingw
  builds are the same as before. libc++-dev and libc++abi-dev are removed from the Raspberry Pi steps in posix.rst.
  Existed since 3.7.3.
- Fix: the build failed with a current macOS SDK (MacOSX 27.2, its libc++ includes fewer headers transitively):
  avs_core/core/cache.cpp called free and realloc (audio cache) without including <cstdlib>, it compiled only
  because other headers happened to bring it in. Found with a Windows-hosted cross build for macOS arm64
  (llvm-mingw clang, lld Mach-O, the SDK from Apple's Command Line Tools). Existed since 3.7.3 (audio cache).
- Fix: macOS, x86_64 build on an Apple silicon Mac (the Intel half of a universal package): the SIMD choice
  followed the host CPU (CMAKE_SYSTEM_PROCESSOR arm64), so NEON was switched on and the build failed for x86_64.
  CMAKE_OSX_ARCHITECTURES decides now: x86_64 gives the Intel SIMD code, arm64 the NEON code. A list of more
  than one architecture (arm64;x86_64) stops with a message: the NEON and the Intel code, with their per-file
  flags, cannot be compiled in one pass; build each architecture in its own folder and join them with
  lipo -create. (The 3.7.5 universal package was built in one pass without any SIMD code, both halves C only.)
  Existed since 3.7.6 (NEON switched on automatically).
- New: macOS cross build on Windows (docs: contributing/cross_macos.rst): llvm-mingw clang, lld as ld64.lld,
  Apple's MacOSX.sdk from the Command Line Tools (helpers/extract_macos_sdk.py). Toolchains
  clang-macos-arm64.cmake / clang-macos-x86_64.cmake (clang-macos.cmake): install prefix /usr/local (compiled in
  as the system plugin folder), install names "@rpath/" (the Ninja generator on Windows wrote "@rpath\"),
  install_name_tool = llvm-objcopy under that name.
  build_release.bat (BUILD_MACOS): arm64 and x86_64 builds with ConvertStacked, Shibatch, TimeStretch (static
  SoundTouch, makesoundtouch.bat) and ImageSeq (static DevIL chain, makedevil.ps1 -Target macos-arm64 /
  macos-x86_64), joined into AviSynthPlus_<build>_macOS_10.15+_universal-filesonly.tar.xz, the layout of the
  official macOS packages (usr/local/lib with the libavisynth links, lib/avisynth, include, pkgconfig).
  Universal files with helpers/macho_lipo.py (no lipo on Windows; the slices unchanged, their ad hoc
  signatures valid), the archive with helpers/make_macos_package.py. Compiled and linked only, not run on a
  Mac yet.
  The installer AviSynthPlus_<build>_macOS_10.15+_universal.pkg (helpers/make_macos_pkg.py), without Apple's
  pkgbuild/productbuild, in the structure of the official 3.7.5/3.7.6 installers: a xar product archive
  (Distribution with the macOS 10.15 check and hostArchitectures arm64,x86_64; welcome, conclusion, license
  pages) around the component package (PackageInfo, Bom, gzip'd odc cpio Payload to /Library/AviSynth+/<ver>,
  postinstall copying include, lib, share to /usr/local). The Bom writer was checked against the official
  installers: for their payloads it gives the same record for every file, symlink and Mach-O file (thin and
  universal, with the per-slice checksums); differences only from the Mac they were made on (folder sizes
  with .DS_Store, the path count). Unsigned, like the official ones (signing and notarization need the paid
  Apple Developer Program).
- New: make_release.bat (make_release.ps1, the release build) makes the macOS packages too: variants macos-arm64
  and macos-x86_64, in the default list (they need Apple's SDK and ld64.lld; a clear error otherwise). Stage
  deps: makedevil.ps1 -Target macos-*, makesoundtouch.bat; build: the clang-macos toolchains; check: only
  /usr/lib/libSystem.B.dylib and libc++.1.dylib used, install name @rpath/<name>, CPU and minimum macOS (11.0 /
  10.15), LC_CODE_SIGNATURE on arm64, /usr/local/lib/avisynth in the core; pack:
  <name>_macOS_10.15+_universal-filesonly.tar.xz (one architecture: _macOS_11.0+_arm64 / _macOS_10.15+_x86_64);
  installer: <name>_macOS_10.15+_universal.pkg; both in <name>-SHA256SUMS.txt. The Windows packs and
  installers are made only when Windows variants are built (a macOS-only run needs no Inno Setup).
- New: make_release.bat -VcRedist both|redistonly|noredistonly (default both): every x86/x64 Windows installer
  also as <name>_no_vcredist<suffix>.exe, without the bundled VC++ redistributable (XP installer 33.3 -> 13.6 MB),
  with <name>-release-notes-vcredist.md: the runtime each one needs (Windows 10/11, Windows 7: 14.44, XP: 14.27 or
  14.28) and its download links. ARM64 and macOS packages are not affected.
- make_release.bat: DEPS_BUILD=auto rebuilds a dependency chain when a pinned tag moved (before: only commit pins
  were compared); stage "upstream" (also at the start of deps) reports newer upstream releases, report only.
  Pins: xz 5.8.5, libdeflate 1.27 (XP stays at 1.25); SoundTouch 2.4.1.
- Fix: make_release.bat -Stages a,b / -Variants a,b: powershell -File passed the comma list as one string, so
  "unknown variant 'a,b'"; the lists are split now. The documented "-Variants x64-v145,arm64" did not work
  through the .bat before.
- Fix #531: GCC build with LTO (-flto) failed at link time on x86/x64 Linux:
  "inlining failed in call to 'always_inline' prepare_effective_mask_for_row_float_sse41: target specific
  option mismatch". The force-inlined SSE4.1 function, defined in another source file, was called from a
  function without the SSE4.1 target; LTO tried to inline it across the files.
  The caller now has the SSE4.1 target, and the needless force-inline was removed (also from the AVX2 twin).
  Existed since 3.7.6.
- Fix: MinGW/llvm-mingw builds (Windows ARM64, GCC x86/x64) had no version resource in AviSynth.dll, so the
  File and Product version showed n/a. The resource is now compiled for MinGW too, as it is for MSVC. Its copyright
  sign is written as (C), because llvm-rc rejects the cp1252 character. Existed since 3.4.0.
- Linux/macOS/BSD: the core exports only the C API (avs_*) and CreateScriptEnvironment / CreateScriptEnvironment2,
  as the Windows DLL does (about 5000 symbols before). Hidden default symbol visibility; on ELF platforms (Linux,
  BSD) also a linker version script generated from avisynth_c.h. Plugins no longer get the core's BitBlt,
  GetBitmapFont, DrawString*, UnQuote, AVS_linkage etc. substituted for their own copies when a host loads the core
  with RTLD_GLOBAL.
  The type_info of the exception classes thrown across the boundary, AvisynthError and IScriptEnvironment::NotFound,
  stays exported: new macro AVS_EXCEPTION_EXPORT (avs/capi.h, default visibility on POSIX) on both classes, and
  their _ZTI/_ZTS symbols in the version script. libc++abi (macOS, Linux clang with libc++) matches a catch by
  type_info address, so with a hidden copy in the core a host's catch (IScriptEnvironment::NotFound) or
  catch (AvisynthError&) did not match and the exception ended in catch (...). libstdc++ (GCC) compares the names,
  so GCC builds were not affected. Tested: Linux x64 clang 21 + libc++, core and C++ host: NotFound from Invoke,
  AvisynthError from ThrowError and from a script error, 0/3 caught before, 3/3 now. Found by AVSMeter's macOS test.
- Interface version 14.1: AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION = 1 (avisynth.h, avisynth_c.h), no API change.
  It marks the _Range / _ColorRange alias, so a plugin can check whether the AviSynth it runs on understands
  _Range (before, only _ColorRange): AEP_INTERFACE_VERSION > 14, or 14 with AEP_INTERFACE_BUGFIX >= 1.
- Interface version 14.2: AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION = 2, no API change. It marks UTF-8 scripts with
  BOM, so a host can check before it puts a BOM in front of the text it passes to Eval (older versions refuse it):
  AEP_INTERFACE_VERSION > 14, or 14 with AEP_INTERFACE_BUGFIX >= 2. C API loader: new has_at_least_v14_2.
  See https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/FilterSDK/FilterSDK.html#what-s-new-in-the-api-v14
- Interface version 15 (AVISYNTH_INTERFACE_VERSION = 15, bugfix version 0): 16 bit float (half precision)
  samples, the first step of Float16 support.
  - pixel_type sample bits code 3 (was reserved): CS_Sample_Bits_F16. Formats CS_YUV444PH, CS_YUV422PH,
    CS_YUV420PH, CS_YUV440PH, CS_YUV411PH, CS_YUV410PH, CS_YH, CS_RGBPH, CS_RGBAPH, CS_YUVA444PH ... CS_YUVA410PH,
    CS_YAH; no packed RGB. C API: AVS_CS_SAMPLE_BITS_F16, AVS_CS_xxxPH, AVS_CS_YH, AVS_CS_YAH.
  - BitsPerComponent() is 16 and ComponentSize() is 2 for them, as for 16 bit integer, so neither tells the
    sample type: new VideoInfo::IsFloat16 (16 bit float) and VideoInfo::IsFloatSample (32 or 16 bit float), two
    new AVS_Linkage entries. Built with an older header or run on an older core: IsFloat16 false,
    IsFloatSample = BitsPerComponent() == 32. C API: avs_is_float16, avs_is_float_sample.
  - NumComponents, BitsPerPixel, RowSize, BMPSize as for the 16 bit integer twin; NewVideoFrame accepts the
    new formats.
  - avisynth_c.h: AVSC_HEADER_INTERFACE_VERSION, the header's interface version as a preprocessor macro (the
    AVISYNTH_INTERFACE_VERSION enum cannot be tested with #if). C API loader: has_at_least_v15, the two new
    functions with an avisynth_c.h from V15 on (it still compiles with a V14 header), fallbacks on older
    cores: avs_is_float16 false, avs_is_float_sample true for 32 bit float.
  - Older plugins see such a clip as 16 bit (BitsPerComponent 16, ComponentSize 2): one that decides by these
    alone would process it as 16 bit integer (wrong output, no crash: same frame sizes). One that compares
    pixel_type with a list rejects it.
  - Script names (PixelType, ColorSpaceNameToPixelType, pixel_type parameters): YUV444PH, YUV422PH, YUV420PH,
    YUV440PH, YUV411PH, YUV410PH, YH, RGBPH, RGBAPH, YUVA444PH ... YUVA410PH, YAH (VapourSynth style: H half,
    S single); aliases like the existing F32 ones (FFmpeg style: GRAYF16, YAF16, GBRPF16): YUV444PF16 ...
    YUVA410PF16, RGBPF16, RGBAPF16, YF16, YAF16. PixelType returns the H name.
  - (Conversions: step 3; filters: step 4.)
- 16 bit float, step 2: scripts.
  - BuildPixelType: the bits parameter takes a float value for a float format: bits=16.0 (or float(16)) is 16 bit
    float, giving "YUV420PH", "YUVA410PH", "RGBPH", "RGBAPH", "YH", "YAH"; bits=32.0 is the same as 32; bits=16
    (int) stays 16 bit integer; other float values are an error. Before, a float bits value was an error, so no
    script changes meaning. A 16 bit float sample_clip gives the H name. compat=true with 16.0: error.
    The same rule will be used by the other bits parameters (ConvertBits, ConvertToXXX).
  - New script functions IsFloat16(clip) (16 bit float samples) and IsFloatSample(clip) (32 or 16 bit float).
  - BlankClip: 16 bit float clips get the same colors as 32 bit float ones, rounded to 16 bit float (round half to
    even): color and color_yuv (limited range Y, chroma 128 = 0.0, as for float), and colors=[...] as-is. Out of
    half range values give infinity. Before, the color shift used "bits != 32" as the integer test, which would
    have taken 16 bit float as 16 bit integer.
  - Info: "BitsPerComponent: 16 (float)" for 16 bit float. (The text itself is not drawn right on 16 bit float yet.)
  - Temporary errors, removed when the filter can write 16 bit float: ColorBars, ColorBarsHD, ColorBarsUHD and
    Version with a 16 bit float pixel_type, Expr format="...PH", ShowRed/Green/Blue/Alpha/Y/U/V pixel_type, Overlay
    output="...PH".
  - avs_core/core/float16.h: scalar 16 bit float <-> float conversion (round half to even). Checked bit by bit
    against x86 F16C for all 65536 16 bit floats and all 2^32 float bit patterns, NaNs included.
- 16 bit float, step 3: conversions.
  - Rows of 16 bit float <-> 32 bit float (convert/convert_float16.*): C, x86 AVX2 + F16C (vcvtph2ps/vcvtps2ph,
    dispatched on AVX2 and F16C; F16C by a function attribute for GCC/Clang), x86 AVX-512 (zmm, dispatched
    on the AVX-512 base group), AArch64 NEON (fcvtl/fcvtn).
    All bit-identical to the C code for all 65536 16 bit floats and all 2^32 float bit patterns: x86 checked on
    an F16C CPU, NEON under qemu and on a Raspberry Pi 5. The SIMD rows work on padded rows (16 samples per step,
    as most converters). Speed on the Pi 5: about 4.8 Gsamples/s on a row in L1, 1.6-2.0 on a 4K plane (memory
    bound); 2x8 and 4x8 unrolled loops were not faster.
  - ConvertBits: bits takes a float value as BuildPixelType does: 16.0 is 16 bit float, 32.0 the same as 32.
    16 bit float follows the 32 bit float rules (value range, limited range, fulls/fulld). A 16 bit float source
    is widened to 32 bit float (exact) row by row, then the 32 bit float code runs (range change, rounding
    and clamping to integers): the result equals the one from the same clip in 32 bit float. A 16 bit float
    target gets the 32 bit float result rounded once. Dither from 16 bit float goes through a 16 bit integer
    step, as from 32 bit float; dither into 16 bit float is an error. Planar only. ConvertBits() keeps 16 bit
    float; ConvertTo8bit/ConvertTo16bit/ConvertToFloat take 16 bit float sources.
  - ConvertToYUV420/422/444/411/440/410, ConvertToYUVAxxx, ConvertToY, ConvertToYA, ConvertToPlanarRGB(A): bits=16.0
    for a 16 bit float output, bits=32.0 accepted. A 16 bit float source is converted as 32 bit float and, without
    bits, the output is 16 bit float again. ConvertToRGB24/32/48/64, ConvertToYUY2 and the YV12/YV16/YV24/YV411/Y8
    names take 16 bit float sources. ConvertToRGB (adaptive packed RGB) needs bits for a 16 bit float source, as
    for 32 bit float.
  - ColorBars, ColorBarsHD, ColorBarsUHD: 16 bit float pixel_type (the 32 bit float bars rounded); the temporary
    error of step 2 is gone.
  - VfW export: 16 bit float YUV 4:2:0/4:2:2/4:4:4 (and YUVA 4:4:4) are mapped to 16 bit integer as 32 bit float
    is; 4:1:1/4:1:0/4:4:0 to 8 bit as the other bit depths; planar RGB(A) to RGB64 when that option is on.
  - The float row buffer of the 16 bit float paths is one row: strips of 1 row up to the whole plane measured the
    same (helper/float16/strip_bench.cpp).
- ConvertBits: 32 bit float to 32 bit float with a range change (fulls != fulld) has AVX2 and AVX-512 code
  (convert_float_to_float_avx2, convert_bits_avx512b.cpp), dispatched on AVX2 / the AVX-512 base group.
  (x - src_offset) * mul + dst_offset with FMA, decided 2026-12-06: up to 1 ULP different from the C/SSE2 code,
  which rounds the product first (as the AVX2 integer to float conversion already did). AVX2 and AVX-512 give the
  same bits. Speed, 4K, one thread, i7-11700 (helper/float16/f2f_bench.cpp): whole 32 bit float frames 7 ms
  (4:2:0) / 14.5 ms (4:4:4) for C, AVX2 and AVX-512 alike: memory bound, the SSE2 C code was enough there. It
  pays inside the 16 bit float paths, where the rows stay in the cache. ARM64: the C code is NEON-vectorized by
  GCC at -O3 (fused fmla), no separate NEON code.
- ConvertBits, 16 bit float range change: fused one-pass functions for half -> half, half -> 32 bit float and
  32 bit float -> half with fulls != fulld (convert_float16.h: convert_range_h2h/h2f/f2h, AVX2 + F16C and
  AVX-512; one loop template with loader / storer classes for the sample types). They load, widen exactly, apply
  (x - src_offset) * mul + dst_offset with FMA and narrow once: the same bits as the row buffer path with the
  AVX2/AVX-512 float range function, which stays for CPUs without them (C) and for half <-> integer.
  Speed, 4K, one thread, i7-11700 (helper/float16/f2f_bench.cpp): 4:2:0 half -> half 4.4 ms (row buffer
  4.1-4.9), 4:4:4 8.2-9.2 ms (9.7-10.4): memory bound, 0-10% gain.
- 16 bit float, step 4: the built-in filters, by a central float32 wrap (core/float16_wrap.*).
  - When a built-in function gets a 16 bit float clip and has no 16 bit float code, the core converts its 16 bit
    float clip arguments to 32 bit float (exact, ConvertBits(32)), calls it, and converts a 32 bit float clip
    result to 16 bit float (ConvertBits(16.0)). The result is the function's 32 bit float result rounded once,
    the same a native 16 bit float version computing in float gives. In a chain every filter rounds its result.
  - One place for all: FilterConstructor::InstantiateFilter and the runtime branch of Invoke_ (calls from
    GetFrame, e.g. inside ScriptClip). No filter can be left out by mistake: a new built-in filter is wrapped.
  - Not wrapped: functions with 16 bit float code (ConvertBits, ConvertToXXX, BlankClip, ColorBars), filters that
    only move pixels (Crop, Flip, Turn, Trim, Splice, Select..., Stack, field/frame order, SwapUV...), script
    and property functions (Width, PixelType, IsFloat16, propGet..., Eval...), audio and cache functions.
    Statistics (AverageLuma, YPlaneMax...) get their input as 32 bit float: the numbers are those of the 32 bit
    float clip. The plane filters (ExtractY, UToY, YToUV, CombinePlanes...) are wrapped: they also fill planes
    with integer values. The lists are in avisynth.cpp, next to the built-in function tables.
  - Output format parameters (Expr format, Overlay output, Show* and Version pixel_type, CombinePlanes
    pixel_type): a 16 bit float format there is made as 32 bit float and rounded. The temporary "not supported
    yet" errors of step 2 are gone. As for 32 bit float, ShowRed / Overlay need a float source for a float output.
  - Plugins (C++ and C, also the bundled ones) are not wrapped: they get the 16 bit float clip as it is
    (IsFloat16, avs_is_float16 tell them).
  - Test: helper/float16/phase3.cpp, every case F(H) == float_to_half(F(W)) with W the exact 32 bit float copy
    of H (62 cases, wrapped and byte-moving filters, ScriptClip runtime calls, output formats).
- 16 bit float, step 5: Expr, native (no more float32 wrap, no format string catching).
  - Loads (x, and relative x[dx,dy] with every border mode) widen the half pixels exactly, the expression runs in
    32 bit float, the store rounds to the nearest 16 bit float (round half to even, as ConvertBits). No clamp, as
    for 32 bit float; above 65504: infinity.
  - 16 bit float is float for the expression: scale_inputs, clamp_float, floatUV shift and the constants (ymin,
    range_max...) as for 32 bit float (ExprBits). format="YUV420PH" from any input; 16 bit float input to any
    output format.
  - x86 JIT: SSE2/SSE4.1, AVX2 and AVX-512 code (vcvtph2ps / vcvtps2ph, the instructions the code inherited from
    VapourSynth's Expr, completed: format selection, relative loads, zmm). They need F16C: a CPU without it (SSE
    only, before Ivy Bridge) runs a 16 bit float plane in C. C: both interpreters (vector and scalar).
    aarch64: the NEON JIT, see below.
  - The "copy" shortcut (expression "x") compares the sample type too: 16 bit float to 16 bit integer converts.
    The constant "fill" shortcut writes the 16 bit float value. LUT mode: not for float (as for 32 bit float).
  - Test: helper/float16/phase5.cpp, 501 cases, every x86 path (opt=1,2,3,5,6), each Expr(H) == float_to_half of
    Expr(W) on the same path (arithmetic, math functions, relative loads with all border modes, two inputs,
    scale_inputs, clamp_float, half <-> integer and float output, fill and copy). Speed (helper/float16/
    expr_bench.cpp, 4K 4:2:0, one thread): "x 0.5 * 0.1 +" C 62-66 ms, SSE2 5, AVX2 4, AVX-512 4-5 ms;
    32 bit float: C 32, JIT 7-7.5 ms (half moves half the bytes).
- 16 bit float, step 5b: the aarch64 NEON JIT of Expr loads and stores 16 bit float.
  - fcvtl / fcvtl2 (16 bit float to float, exact) in the loads, also the relative loads and their edge gathers;
    fcvtn / fcvtn2 in the store (round by FPCR, to nearest even by default, as the C code and x86). Base ARMv8
    conversions, no FP16 arithmetic extension. Encodings checked against llvm-mingw's assembler
    (helper/expr_jit_check/a64enc_test: 10681 words, FCVTL/FCVTN included) and Arm's A64 XML.
  - Rows of relative loads are not hoisted for 16 bit float (as for 32 bit float): hoisting measured the same.
  - RPi 5, native GCC 14 build: helper/float16 phase1..phase5 all pass (phase5: 501 Expr cases, C and NEON).
    4K 4:2:0, one thread, ms per frame: "x 0.5 * 0.1 +" half 9.2 (C 103), 32 bit float 11.6-12.0, 16 bit
    integer 13.2; "x[-1,0] x[1,0] + x 2 * + 0.25 *" half 15.7 (C 260), 32 bit float 10.7, 16 bit integer 21.7.
- 16 bit float, step 6: the plane filters (planeswap.cpp), native; they left the float32 wrap (the Swap table is
  "none" again, CombinePlanes' pixel_type is not caught any more).
  - Output formats keep the source's sample format: the family or'd with its sample bits (CS_GENERIC_Y | bits
    and so on) instead of a switch over the bit depth, which turned 16 bit float into 16 bit integer (Y16).
  - Filled planes in 16 bit float, the 32 bit float value rounded: neutral chroma (UToY), the luma 126/255 and
    opaque alpha (YToUV without clipY), missing planes of CombinePlanes (chroma 0, alpha 1.0, black).
  - Clips of the same bit depth but another sample type (16 bit float and 16 bit integer) are rejected by YToUV
    and CombinePlanes.
  - The wrap's mode lookup is one hash lookup per built-in function call now (a table built once).
  - Test: helper/float16/phase3.cpp (68 cases, the plane filters with their fills), tests_phase3.txt.
- 16 bit float, step 7: Show* (ShowChannel in layer.cpp), native; out of the float32 wrap, their pixel_type is not
  caught any more.
  - Output format: 16 bit float sources (planar only) give YUV444PH / RGBPH by default; the short names get
    "H" / "PH" ("y" -> YH, "rgbap" -> RGBAPH, "yuv420" -> YUV420PH). A 16 bit float source with a 16 bit integer
    format, packed RGB64 included, or the reverse, is an error (the bit depth check alone passed them).
  - Fills in 16 bit float: neutral chroma 0.0, opaque alpha 1.0. The plane itself is copied as it is.
  - Test: helper/float16/phase3.cpp (76 cases, 8 Show* cases against the 32 bit float result), tests_phase3.txt.
    tests_phase2.txt: ShowRed(RGB32, pixel_type="YH") now says "must be 16 for YH" (was "32 for Y32", from the
    wrap's format rewrite).
- 16 bit float, step 8: Overlay, out of the central wrap. Overlay::Create does the 32 bit float pre/post itself,
  as it does for YUY2 and packed RGB (convert in, convert back): half base, overlay and mask clips to 32 bit float
  (exact), a half output= given to the filter as its 32 bit float twin, the result rounded to half when output=
  names a half format, or without output= when the base clip is half. The output string is Overlay's own
  parameter now, not caught by the wrap. Results are the same as before (same conversions, same order).
  - Test: helper/float16/phase3.cpp (78 cases, Overlay with mask and with an offset RGBA overlay),
    tests_phase3.txt (output formats, half/float mixes, 16 bit integer output error).
- 16 bit float, step 9: Version reads its 16 bit float pixel_type (or clip=) itself: the 32 bit float message
  clip + ConvertBits(16.0), then SingleFrame (as ColorBars: frame 0 converted once, static for every frame
  number). With that no function needs its output format caught: the wrap's
  format parameter (format_param, the 32 bit float twin rewrite) is removed; the wrap only converts 16 bit float
  clip arguments and rounds a 32 bit float result back.
  - Test: helper/float16/phase3.cpp (79 cases, Version clip=YUV420PH), tests_phase3.txt.
- 16 bit float, step 10: the resizers, native; the Resample table left the float32 wrap.
  - Vertical: the 32 bit float kernels (C, SSE2, AVX2, AVX-512, NEON) are templates on loader / storer classes
    (as the fused ConvertBits functions): 16 bit float is widened in registers (F16C vcvtph2ps, NEON fcvtl; SSE2
    and C: scalar), the arithmetic is unchanged, the store rounds to nearest even (vcvtps2ph, fcvtn). The 32 bit
    float instantiation is the old code. Chosen as the 32 bit float kernel is, so the result is bit-identical to
    ConvertBits(32) - resize - ConvertBits(16.0) on every CPU level (an AVX2 CPU without F16C, none known, would
    take the SSE2 one). Reads half the bytes: a vertical-only resize is quicker than in 32 bit float.
  - Horizontal: its 32 bit float kernels gather and permute source samples, so they keep reading 32 bit float:
    strips of rows (the program's max_scanlines) are widened into a 32 bit float buffer and the result is rounded
    from a second one (the padded row functions of ConvertBits). No frame-sized copy.
  - Two passes (width and height change): the first gives 32 bit float to the second (one rounding at the end, as
    the wrap did); PointResize keeps 16 bit float between them (it only copies samples).
  - Speed (helper/float16/resize_bench.cpp, 3840x2160 4:2:0 source, one thread, i7-11700 AVX-512, fps half /
    wrap / 32 bit float): Spline36Resize(1920, 1080) 109 / 65 / 117, LanczosResize(7680, 4320) 44 / 18 / 37,
    BilinearResize(3840, 1080) 557 / 83 / 296, BicubicResize(1920, 2160) 145 / 76 / 242, PointResize(1920, 1080)
    131 / 76 / 177.
  - Test: helper/float16/phase6.cpp, 756 cases: 9 formats (odd sizes, 4:1:1, YUVA, RGBAP, Y) x 21 resizes (every
    kernel, one and two passes, both pass orders, sub-pixel windows, force) x CPU levels (all, avx2, sse2, none),
    each R(H) == float_to_half(R(W)). ARM64: compiles with llvm-mingw; qemu (WSL, GCC 12 cross build): phase6
    378/378 (NEON and C).
- 16 bit float, step 11: Merge, MergeChroma, MergeLuma, native; the Merge table left the float32 wrap.
  - The 32 bit float kernels, weighted (SSE2, AVX2, NEON; in overlay/blend_common*) and average (C, SSE2, AVX2),
    are templates on a sample IO class: 16 bit float widened at the load (F16C, NEON fcvtl; SSE2 scalar),
    rounded once at the store, the arithmetic unchanged; the 32 bit float instantiation is the old code. Chosen
    as the 32 bit float kernel is, so bit-identical to the wrap on every CPU level. merge_plane_float16 (full
    planes, padded rows: no scalar tails).
  - The C weighted merge for 16 bit float widens a row into 32 bit float and calls the 32 bit float C function:
    a twin loop was 1 ULP off on AArch64 GCC, which contracted p1 * inv + p2 * w into an FMA differently in the
    vectorized 32 bit float loop and the scalar 16 bit float one.
  - The weight rules (0 and 1 return a clip, 0.5 averages) follow 32 bit float for 16 bit float (is_float), not
    the integer weight scale of the 16 bits.
  - MergeLuma: a 16 bit float and a 16 bit integer clip (the same component size) are refused.
  - Test: helper/float16/phase7.cpp, 425 cases (Merge weights 0 / 0.3 / 0.5 / 0.75 / 0.999 / 1, MergeChroma,
    MergeLuma with another planar format; 9 formats; CPU levels all, avx2, sse2, none), each F(H1, H2) ==
    float_to_half(F(W1, W2)). qemu AArch64 (NEON and C): 213/213; phase1..phase6 pass there too.
  - RPi 5, native GCC 14 build: phase1..phase7 all pass (NEON and C; phase6 378/378, phase7 213/213).
    Resizers, 3840x2160 4:2:0 source, one thread, fps half / wrap / 32 bit float (NEON): Spline36Resize(1920,
    1080) 37 / 30 / 41, LanczosResize(7680, 4320) 8.0 / 6.5 / 8.3, BilinearResize(3840, 1080) 127 / 58 / 149,
    BicubicResize(1920, 2160) 55 / 40 / 68, PointResize(1920, 1080) 65 / 44 / 72: quicker than the wrap, not yet
    as quick as 32 bit float (the vertical NEON half load widens 4 samples per load; the H pass uses strips).
- 16 bit float resizers on ARM64 (NEON), vertical pass: 8 samples per load and store (one 128 bit load widened by
  fcvtl / fcvtl2, one store narrowed by fcvtn / fcvtn2) instead of 4. 32 bit float uses the same loop (two
  128 bit loads): the same instructions per lane, the same output (RPi 5: 672 32 bit float resize cases hash-equal
  to r5128, NEON and C). RPi 5 BilinearResize(3840, 1080) from 4K 4:2:0, 16 bit float: 127 -> 132 fps.
  The horizontal pass stays on 32 bit float row strips (each source pixel widened once per row). Tried: the NEON
  32 bit float H kernel loading 16 bit float per tap. Neighbouring output pixels share taps, so a source pixel is
  widened 4-12 times (2x down to 2x up), and fcvtl competes with the FMAs: BicubicResize(1920, 2160) 55 -> 53 fps,
  LanczosResize(7680, 4320) 8.0 -> 6.4 fps; 32 bit float in, 16 bit float out (stores only): no gain. Not kept.
  See https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/FilterSDK/FilterSDK.html#what-s-new-in-the-api-v15
- 16 bit float, step 12: Levels, Limiter, RGBAdjust, native; the Levels table left the float32 wrap (Tweak and
  MaskHS stay on it: they change U and V together).
  - A pointwise filter (each output sample depends only on the same plane's input sample) is a table per plane on
    16 bit float: 65536 input values. core/float16_pointwise.cpp makes the table with the filter's own 32 bit float
    code: the filter runs once on a 256x256 4:4:4 32 bit float frame holding every 16 bit float value (widened),
    followed by ConvertBits(16.0). Each entry is the wrap's result for that value on the same CPU path; NaN and
    infinity included. The frames then go through the tables in place (identity tables, e.g. an untouched alpha
    plane, are skipped). The 32 bit float filter code is not changed.
  - Not pointwise: Levels dither=true (position dependent), Limiter show= (marks by the other planes), RGBAdjust
    analyze=true (draws text) and conditional=true (per frame parameters). These run the wrap's steps inside the
    filter: ConvertBits(32), the filter, ConvertBits(16.0).
  - Speed (helper/float16/levels_bench.cpp, 3840x2160 4:2:0 or RGBP, one thread, fps half / wrap / 32 bit float):
    i7-11700: Levels(0.1, 1.5, 0.9, 0.05, 0.95) 118 / 7.1 / 6.6, Levels without gamma 125 / 45 / 67, Limiter()
    127 / 46 / 60, RGBAdjust(1.2, 0.9, 1.1, rg=1.5) 68 / 4.8 / 5.3, RGBAdjust(1.2, 0.9, 1.1) 58 / 8.0 / 10.
    RPi 5 (NEON): Levels with gamma 55 / 4.1 / 4.2, without 55 / 40 / 52, Limiter() 55 / 40 / 52, RGBAdjust 26 /
    1.7 / 1.8. Limiter show="luma": 51 / 49 / 73 (x86), the wrap's steps.
  - Test: helper/float16/phase8.cpp, 448 cases (Levels gamma / coring / dither, Limiter limits, paramscale,
    min > max, show=, RGBAdjust scale / bias / gamma / alpha / analyze, Tweak, MaskHS; 8 formats; CPU levels all,
    avx2, sse2, none), each F(H) == float_to_half(F(W)). qemu AArch64 and RPi 5 (GCC 14, NEON and C): 224/224;
    phase1..phase7 pass there too.
- RGBAdjust, 32 bit float: per channel, gamma 1 (the default, no rg/gg/bg/ag) skips the double precision pow;
  pow(x, 1.0) returns x, so the output is the same (14 cases incl. alpha, negative scale, analyze: hash-equal to
  r5129 on x86 at all, avx2, sse2, none, and on the RPi 5, NEON and C). 4K RGBP, one thread, fps:
  RGBAdjust(1.2, 0.9, 1.1) 10 -> 43 (i7-11700), 1.8 -> 20 (RPi 5); RGBAdjust(1.2, 0.9, 1.1, rg=1.5) (G and B
  skip it) 5.3 -> 6.8, 1.8 -> 4.6. The 16 bit float tables are made faster too.
- 16 bit float, step 13: ColorYUV, Invert, Greyscale native by the per plane tables of step 12 (Color and Greyscale
  tables and Invert left the float32 wrap).
  - ColorYUV (its 32 bit float code is an Expr): tables when no analyze, autowhite, autogain, conditional or
    showyuv; those run the wrap's steps inside. The _ColorRange it writes (levels="TV->PC" etc.) depends on the
    source's frame properties: it is taken from a ColorYUV instance on the 32 bit float source and written on each
    table path frame (new optional per frame hook of Float16Pointwise).
  - Invert: tables for any channels. Greyscale: YUV is tables (the chroma tables are constant: filled, not looked
    up); RGB mixes the channels: the wrap's steps inside.
  - Table frames: a table whose entries are all the same is a fill (Greyscale chroma: 115 -> 146 fps).
  - Speed (helper/float16/levels_bench.cpp, 3840x2160 4:2:0, one thread, fps half / wrap / 32 bit float):
    i7-11700: ColorYUV(gain_y=20, off_y=-5, cont_u=30) 137 / 51 / 120, ColorYUV(gamma_y=50, levels="TV->PC")
    135 / 33 / 55, Invert() 137 / 54 / 145, Greyscale() 146 / 83 / 166. RPi 5: 55 / 27 / 42, 55 / 8.2 / 9.2,
    55 / 46 / 122, 69 / 65 / 100 (the table loop is scalar: about 55 fps for any table at 4K on the RPi 5;
    Invert's 32 bit float NEON code is quicker there).
  - Test: helper/float16/phase8.cpp now 748 cases (ColorYUV gain / offset / contrast / gamma / levels / coring /
    f2c / autogain / analyze / autowhite, Invert channels, Greyscale YUV and RGB), and the _ColorRange property of
    each result must equal the 32 bit float one. qemu AArch64 and RPi 5 (NEON and C): 374/374; phase1..phase7
    pass.
- 16 bit float, step 14: the runtime functions (conditional_functions.cpp) native, out of the float32 wrap.
  - The 32 bit float statistics read through a row source: 32 bit float the frame row, 16 bit float a row widened
    by the SIMD row function. Same loops and order: the values and types of the 32 bit float copy.
  - min / max loop: locals and branchless compares (same semantics); 32 bit float results unchanged.
  - *Difference: 16 bit float with 16 bit integer is refused; with 32 bit float the 16 bit float clip is widened.
  - ScriptClip, 4K, fps half / wrap / 32 bit float (i7-11700): AverageLuma 116 / 70 / 120,
    YDifferenceFromPrevious 109 / 47 / 125, PlaneMinMaxStats(1.0) 57 / 44 / 59. Test: helper/float16/phase9.cpp.
- 16 bit float, step 15: Layer table native; Mask, ColorKeyMask, Subtract stay on the float32 wrap.
  - Layer: the base window under the overlay (rounded out to the chroma grid) is cropped, run by the 32 bit float
    Layer, rounded to 16 bit float and pasted back; samples outside it are not touched.
  - ResetMask: per plane tables (a fill); MergeRGB/MergeARGB: plane copy, target RGBPH/RGBAPH ("y", "rgbap" too).
  - 4K, one thread, fps half / wrap (i7-11700): Layer 640x360 overlay 66 / 29, ResetMask 67 / 34, MergeRGB 20 / 9.
    Tests: helper/float16/phase10.cpp, layer_bench.cpp.
- 16 bit float, step 16: Text table native; Compare refuses 16 bit float itself (no float support, as before).
  - Bitmap font: the 32 bit float renderer on a 32 bit float copy of the text rectangle (+ chroma kernel margin),
    rounded back once; one copy for all lines of a multi-line text (shared chroma samples are rounded once).
  - GDI (Subtitle, gdi=true): the 32 bit float formula per touched sample, 16 bit float load / store.
  - ShowCRC32: CRC of the 16 bit float bytes (was: of the 32 bit float copy). Info: the real format.
  - 4K, one thread, fps half / wrap (i7-11700): Text 387 / 51, Subtitle 393 / 57. Tests: helper/float16/phase11.cpp,
    text_bench.cpp.
- 16 bit float, step 17: AddAlphaPlane native: alpha fill is the 16 bit float code of the 32 bit float value
  (opacity / mask as for 32 bit float); a 32 bit float mask clip is rounded, a 16 bit integer one refused.
  Test: helper/float16/phase10.cpp.
- 16 bit float, step 18: Bob off the float32 wrap: its two vertical resizers are the native 16 bit float ones.
  RemoveAlphaPlane was already native (pixel_type keeps the sample type). Tests: phase6.cpp, phase10.cpp.
- 16 bit float, step 19: AddBorders, LetterBox off the float32 wrap (the Transform table is native now): the
  border is the 16 bit float code of the 32 bit float color. With r= the blur still runs on a 32 bit float copy,
  since a 16 bit float border cannot hold the exact color it starts from. Test: phase6.cpp.
- 16 bit float, step 20: Tweak, MaskHS off the float32 wrap. Tweak runs its 32 bit float code on strips of 16
  rows widened to 32 bit float (F16C / NEON row converters), the dither patterns kept in place; MaskHS reads
  16 bit float and writes a YH mask. Tests: phase8.cpp, levels_bench.cpp.
- 16 bit float, step 21: Focus off the float32 wrap. Blur / Sharpen: both passes in one filter on 32 bit float
  strips (two native filters would round between them); an output row needs only the source rows
  next to it, so the strips give the whole-plane result. The strips stay in the cache: quicker than 32 bit float.
  TemporalSoften: 32 bit float rows of each frame, the scene change SAD in the 32 bit float summing order.
  SpatialSoften: YUY2 only, as before. Tests: phase12.cpp, focus_bench.cpp.
- 16 bit float, step 22: ConvertFPS off the float32 wrap: the blend is Merge's 32 bit float weighted merge on
  16 bit float loads / stores (F16C / NEON), zone= stays YUY2 only. ConvertBackToYUY2 forwards to ConvertToYUY2,
  which reads 16 bit float itself: off the wrap, the same YUY2 output. Test: phase13.cpp.
- 16 bit float, step 23: Mask, ColorKeyMask, Subtract off the float32 wrap: their 32 bit float code on rows
  widened by the F16C / NEON row converters, the result rounded once (ColorKeyMask: alpha 0 or kept as it is).
  Test: phase13.cpp.
- 16 bit float, step 24: the Edit table off the float32 wrap. Dissolve: Merge's 16 bit float weighted merge.
  Fade*: the color clip is also made in 32 bit float (BlankClip on a 32 bit float template, no source frame is
  converted) and blended with the widened rows: the color rounded to 16 bit float would be 1 ULP off. FadeIO
  builds its two Dissolves itself. Test: phase13.cpp.
- 16 bit float, step 25: the Resize (ReduceBy2), Combine (MultiOverlay) and Misc tables off the float32 wrap.
  ReduceBy2 family: strips of 16 output rows widened to 32 bit float, the float code, one rounding; ReduceBy2 (a
  vertical and a horizontal filter) runs both passes in its horizontal filter, as under the wrap. MultiOverlay,
  SkewRows: move bytes (SkewRows' tail fill: byte 128, as for every format). FixLuminance,
  FixBrokenChromaUpsampling, PeculiarBlend: YUY2 only. Test: phase13.cpp.
- 16 bit float, step 26: the Convolution table off the float32 wrap. GeneralConvolution: its 32 bit float code
  on a ring of matrix size rows widened to 32 bit float, one rounding per output row. (Without the wrap a 16 bit
  float clip would have taken the integer path by its bit depth.) Test: phase13.cpp.
- 16 bit float, step 27: the Histogram table off the float32 wrap, no built-in filter table is wrapped now.
  Classic, Levels, Color, Color2: the 32 bit float drawing reads the source's 32 bit float copy, the source part
  of the output is copied in 16 bit float, only the drawn part is rounded. Luma: a table of all 65536 codes made
  by the 32 bit float formula. The other modes refuse 16 bit float, as 32 bit float. Test: phase13.cpp.
- 16 bit float, step 28: VfW export (AviSource on a script, VirtualDub, ...): every format exports the same bytes
  and FourCC as its 32 bit float copy (silent 16 bit integer YUV, planar RGB(A) as RGB64 with
  OPT_Enable_PlanarToPackedRGB); formats without a FourCC are refused the same way. No code change (since the
  ConvertBits step). Bundled plugins: ImageWriter (DevIL, greyscale) took YH as 16 bit integer, the VirtualDub filter
  proxy took 16 bit float YUV as 16 bit integer: both refuse it now. Test: vfw_export.cpp.
- C API loader (FilterSDK/c_loader): V15 was already in (avs_is_float16, avs_is_float_sample, their fallbacks,
  has_at_least_v15). The example hosts print the clip's bits and sample type (integer or float, by
  avs_is_float_sample: avs_bits_per_component is 16 for 16 bit float too) and the V15 formats.
- Blur, Sharpen, planar 8-32 bit: one filter (AdjustFocusHV) instead of the vertical and the horizontal filter in a
  chain. Per plane and strip of rows the vertical pass runs in place in the output frame, then the horizontal one,
  while the strip is in the cache. Strip height as the horizontal resizer's: 3/4 of the L2 cache (AEP_CACHESIZE_L2)
  over the source + output row bytes (512 KB L2, 4K: 51 rows of 8 bit luma, 12 of 32 bit float); 8-32 rows measured
  about the same, 64+ fall out of L2. Same output (old/new hashes, all formats and CPU levels); whole planes one
  after the other would give only 1.3x. Packed formats: as before.
- Blur, Sharpen, planar: AVX2 kernels for 32 bit float (the 16 bit float buffer too; 8 and 16 bit had them),
  AVX-512 (F+BW) kernels for 8, 16 bit and 32 bit float, both passes. The float kernels use FMA: up to 1 ulp
  off the C / SSE2 output (speed about the same as separate multiply and add: memory bound). 8 bit stays at
  ~450 fps (memory bound). Float horizontal: no C row end (masked last step; AVX2 and AVX-512 give the same
  output), AVX-512 one load per 16 samples, neighbours by valignd (unaligned loads split cache lines).
- C API loader moved from the installed headers to the FilterSDK/c_loader samples.
  Copy the chosen loader and avisynth_c_loader_common.h into your project.
  CMake location: share/doc/avisynth/examples/c_loader.
- New C++17 loader avisynth_c_loader.hpp (avsc::Library), with automatic reference cleanup and API helpers.
  The C variant targets C11; both share compatibility handling and released-version capability flags.
- C API loader: improved load-error diagnostics (avs_load_library_ex / lib.error()), UTF-8 on Windows.
  Windows paths no longer use a fixed MAX_PATH buffer; OS long-path rules still apply.
- C API loader: avs_attach_library / lib.attach() acquires a reference to an already-loaded core.
  For plugins, avs_bind_plugin_library / lib.bind_plugin() binds without retaining a library reference
  or requiring cleanup at plugin unload.
- C API loader: new has_frame_props flag: V9+ and all V8/V9 frame property functions present (false on Win32 3.7.1,
  which is V9 but exports them only with decorated names). Win32 3.7.1 is detected as V9, not V8.
- C API loader: host examples and a plugin example covering both C entry points and 64 bit values.
  Plugin initialization is synchronized with C11/C++ atomics, without TLS or synchronization cleanup.
- C API loader: fallbacks for selected missing APIs on older cores, including V11 value accessors.
  Details and platform restrictions: FilterSDK/C_api.rst, "Dynamic loading".
- avisynth_c.h: the variadic avs_sprintf is declared __cdecl (new AVSC_API_VARARGS, AVSC_CC_VARARGS in avs/capi.h).
  32 bit clang warned that __stdcall is ignored on a variadic function. Same ABI and export name as before.
- C API loader: on 3.7.4/3.7.5 (V11, V11.1) functions registered with the same user_data (e.g. NULL) could get
  mixed up. The loader's avs_add_function(_r) now registers each one with its own user_data and passes the
  plugin's own user_data on to it.
- C API loader: compiles in strict ISO C mode on Linux too (gcc -std=c11: PATH_MAX was missing).
- Windows release: avisynth-build-win\make_release.bat (make_release.ps1) builds the whole release in one run:
  dependencies from pinned sources (DevIL with its image libraries, SoundTouch, DirectShow base classes), all variants,
  check stage (PDB names, Vista+ imports in the XP DLLs), files-only pack, PDB archives, installers, SHA-256 list.
  Variants: default x86/x64 for Windows 10 and later (clang-cl with -ClangCL, then MSVC v145 is the _msvc download;
  without -ClangCL MSVC v145 is the default); _win7 (v143 toolset 14.44 and its redistributable); _xp (v141_xp,
  VC++ 14.27 redistributable); _arm64 (llvm-mingw). build_release.bat stays as it was.
  See contributing/release_full_build.rst.
- Windows installers: ImageSeq has DevIL and its image libraries (libpng, libjpeg-turbo, libtiff, JasPer, ...) linked
  in statically, in every installer, ARM64 and XP included. No DevIL.dll is installed into the system folder any more.
  XP: JasPer is patched to use GlobalMemoryStatusEx instead of the Vista+ GetPhysicallyInstalledSystemMemory; the
  patch checks the source pattern and fails on a JasPer version where it does not match.
- Installer script (avisynth+.iss): build folders (BuildDir32/BuildDir64), redistributable names (VcRedistX86/X64)
  and the minimum Windows version (MinVer) are defines, so one script builds the Windows 10+, Windows 7 and XP
  installers (avisynth+_arm64.iss: BuildDir64). Missing optional files (DevIL.dll, css) are skipped.

Bugfixes:
  Most of these bugs were found by AddressSanitizer (ASan) and UndefinedBehaviorSanitizer (UBSan) builds, or by
  comparing the output of the different CPU paths, then analysed and fixed with AI tools. Some were reported by users.

Bugfixes, bugs in normal use:
- Fix (#534): VideoFrame::GetPixelType() (C: avs_video_frame_get_pixel_type) was wrong for YUV 4:4:4 and 4:4:0 without
  alpha after propSet, propDelete, propClearAll, propCopy, Crop, SeparateFields, SeparateRows, SwapUV, and in any filter
  or plugin that uses MakePropertyWritable or SubframePlanar: YV24 (0xA000030B) became YV411 (0xA0000309).
  SubframePlanar changes RGBA to RGB in the stored pixel_type (it drops the alpha plane), but tested only the
  CS_RGBA_TYPE bit, which is part of the horizontal subsampling (CS_Sub_Width_1) in YUV formats. Now only for RGB.
  The clip's VideoInfo and the pixels were right. Existed since 3.7.3 (GetPixelType, V10).
- Fix: BlackmanResize: keep_center and placement had no effect. Its signature has one more parameter (taps)
  before force than the other resizers, but keep_center was read from the force slot and placement from the
  keep_center slot. A value of the wrong type gives the default, so keep_center was always true and placement
  always "auto" (a debug build asserted). Existed since 3.7.4.
- Fix: SkewRows, above 8 bit: the padding of the last line (when the skewed rows do not fill it) was written as
  byte 128: 0x8080 = 32896 at 10-14 bit (out of range), -4.7e-38 for 32 bit float, -7.6e-6 for 16 bit float
  (black). Now mid grey of the format: 1 << (bits - 1), 0.5 for float. Existed since 2016 (Y16 / Y32 input).
- Fix: BlankClip, AddBorders, LetterBox, YUVA 10-16 bit integer: the alpha byte of color was shifted like Y, U, V
  (255 -> 1020 at 10 bit, 65280 at 16 bit), so an opaque color was not opaque (0.4% of the other clip showed
  through in Layer / Overlay), and the same clip made at 8 bit and converted by ConvertBits gave 65535. Alpha is
  full range everywhere else (RGB(A) fills, 32 / 16 bit float, ConvertBits, ResetMask, AddAlphaPlane): now
  a * max / 255, as the planar RGB(A) fill (255 -> 1023 / 65535). Y, U, V stay shifted (limited range).
  Existed since the 10-16 bit formats (2016).
- Fix: VirtualDub filter proxy (LoadVirtualdubPlugin filters): 32 bit float input stopped with "32 bit float
  colorspaces are supported"; now "float colorspaces are not supported". Existed since 3.4.0.
- Fix: FlipVertical, FlipHorizontal, Y+Alpha (YA) clips: the alpha plane was not copied, the output held whatever
  the new frame's memory had. The alpha copy was inside the chroma plane branch, which YA does not enter.
  Existed since 3.7.6 (new YA formats).
- Fix: ColorKeyMask, 32 bit float (and 16 bit float): a pixel was keyed when each component was at most the key
  color + tolerance, any amount below the key color passed. IsCloseFloat was the unsigned IsClose trick
  (a - b + t <= 2t), which in float has no lower bound; now |a - b| <= t. Existed since r2487.
- Fix: MultiOverlay on Y+Alpha (YA) clips: "GetPlaneWidthSubsampling not available on Y or YA pixel type". The
  constructor took YA for a subsampled format, and GetFrame asked the subsampling of its alpha plane. Existed
  since 3.7.4.
- Fix: two host threads using one environment at the same time shared their call stack state. The per-thread data
  (ScriptEnvironmentTLS) exists only for AviSynth's own threads (Prefetch workers); threads started by the host
  had none and all used the core's copy:
  - GetFrame depth: an Invoke on thread B while thread A was inside GetFrame counted as a runtime call (made from a
    GetFrame, like ScriptClip), which skips the cache and MT mechanism: every filter it made had no cache, for
    good. The unsynchronized ++/-- from two threads could also leave the count wrong for the rest of the session.
  - Invoke depth: Prefetch did not submit jobs on thread A while thread B was inside an Invoke.
  - cache growth suppression (CacheStack saved thread A's flag on thread B and wrote it back) and the UTF-8 script
    flag.
  AvsPmod 2.7.9.7 (doom9 p=2053182, gispos): editing the script after its Fast Clip split while the frame thread
  was still drawing a QTGMC + MCTemporalDenoise frame. The new chain's constructors (masktools2) read frames 0-4
  about 2100 times per second instead of 12 times, the refresh did not return for minutes ("Waiting for avisynth
  clip"), and the play loop stayed at seconds per frame afterwards.
  Now this state (GetFrame depth, Invoke depth, cache growth suppression, UTF-8 script flag) is kept per OS
  thread for every thread (ThreadCallState.h: four thread local values stored like the TLS pointer, TlsGetValue
  on XP builds, no allocation). This is the original Neo deadlock fix design again (2018-03, __declspec(thread)
  counters); a 2018-07 Neo refactor moved them into the per-environment TLS, which all host threads share.
  Single-threaded and Prefetch cache test cases unchanged. Existed since 3.6.0.
- Fix: a script opened in the same process by AviSource("x.avs") (a second environment, through the VfW handler)
  failed with "Avisynth read error: Not supported frame data transfer. up:CPU down:<number>" within the first frames
  when the outer script had Prefetch and the opened one had ColorBars, BlankClip, MessageClip (these wrap their
  clip in OnCPU since 3.7.1) or an explicit OnCPU.
  The outer Prefetch thread reads the inner frames, and there the inner environment's current device is the outer
  environment's CPU device (the per-thread data of an AviSynth thread wins over the environment's own). OnDevice
  compared the two CPU devices by pointer and asked for a CPU to CPU transfer engine, which does not exist.
  Two CPU devices are now one memory: no transfer, the child gets its own device, then the caller's is set back.
  The error message printed the downstream device name with %d (a pointer value), now %s.
  Not fixed: such an inner script still uses the outer thread's other per-thread data too, e.g. its ScriptClip
  sees the outer script's global variables, not its own (see TODO.md). Existed since 3.6.0.
- Fix: Prefetch pattern lock (Prefetcher.cpp): while unlocked, the step of each request was compared to the stored
  step, but the new step was never stored. The stored step stayed 1 (or the last step seen while locked), so from
  a cold start only step +1 could lock. SelectEven / SelectEvery(4) after Prefetch, playing backward, or a GUI
  stepping by 2 never locked and kept prefetching n+1, n+2.., frames nobody asked for. Any constant step locks now
  after 4 equal steps; a different step still locks when switched to while locked, as before.
  QTGMC(Preset="Fast").Prefetch(8): step 2 3.9 s -> 2.7 s, step 4 7.4 s -> 4.2 s, 300 frames backward 6.4 s -> 2.1 s.
  Existed since AviSynth+ MT (2014, "More intelligent pattern detection in Prefetcher").
- Fix: AvsPmod with 10 or more bookmarks on a slow script (QTGMC) recalculated every bookmark on every visit: the
  frame caches did not grow for them since the 3.7.6 change for #270/#379 (grow only for frames evicted twice).
  See the new frame cache sizing above. Regression since 3.7.6.
- Fix: a script switching between two branches that read the same source a few frames apart played at full speed
  in one branch and at a crawl (100% CPU) in the other. Example (doom9 AviSynth+ thread, p=2053022):
    AudioDub(LWLibavVideoSource(source), LWLibavAudioSource(source))
    global clip1 = TDecimate()
    global clip2 = ChangeFPS(24000,1001)
    ScriptClip(clip1, "(int(current_frame / 120) % 2 == 0) ? clip1 : clip2", after_frame=true, local=false)
  In the clip2 stretches each source frame is read twice: by TDecimate (ScriptClip fetches clip1 first, TDecimate
  reads ahead) and by ChangeFPS 10-20 frames later. The source cache did not keep frames evicted only once, so
  every ChangeFPS request decoded again, a backward seek of the source to a keyframe.
  1080p H.264, 2400 frames, linear playback: 3.7.5 9.4-10.9 s, 3.7.6 218 s (225 ms per frame in the clip2
  stretches), r5024 162 s (broken from the 3rd switch on), now 8.9 s (3.7.5 10.5 s in the same run).
  With Prefetch(4) at the end: 3.7.6 23-48 s, now 8.8 s (3.7.5 9.4 s). See the frame cache sizing change above.
  Regression since 3.7.6.
- Fix: Subtitle, Text and any other in-place filter (MakeWritable) copied the whole frame on every frame behind a
  filter that requested frame 0 once more at creation, e.g. a Subtitle on 4:2:0/4:2:2/4:1:1/YUY2 behind another
  one: Subtitle and Text read the _ChromaLocation property of frame 0 when the script is loaded. That request made
  the caches in front of them grow to 1 slot, and a cache of up to 8 slots never shrank, even if it was never
  hit. The slot kept a second reference to every frame, so the next filter could not write into it and had to
  copy it. A cache without any hit in a shrink window shrinks to 0 now. Plugins reading a frame in their
  constructor caused the same. 1080p YV12, BlankClip + three Subtitles: 3.7.5 0.27 ms, 3.7.6 0.79 ms,
  r5024 1.0 ms, now 0.44 ms per frame, 0.30 ms with the Subtitle optimization below (4:4:4 and Y8 were not
  affected: no chroma placement to read).
  Regression since 3.7.6.
- Fix: near the SetMemoryMax limit (MC_NodAndExpandCache), a growing cache took one slot from the least recently
  used cache of the device, but read the size of itself instead of that cache (cache-> instead of old_cache->), and
  set the other cache's limit to that size - 1: it shrank too much, or not at all. Existed since AviSynth+ MT (2014).
- Fix: a GUI play loop longer than the frames fitting under SetMemoryMax froze AviSynth and the GUI (gispos, AvsPmod:
  timeline range of 800 frames played in a loop, QTGMC(Preset="Fast", FPSDivisor=2).Spline36Resize(1920,1080),
  with or without Prefetch). From the 3rd round on every frame took 0.5-0.9 s, memory went to 6.4 GB with the
  default 4 GB limit, and SetMemoryMax(1024) froze the same way. Three causes:
  - The cache registered last (FrontCache, in AvsPmod the display ConvertToRGB32 output, the biggest frames) was
    never shrunk under memory pressure: it was kept out of the list the shrinking walks. It grew to all 800 RGB32
    frames (6.6 GB) while every other cache, QTGMC's temporal ones included, was cut to 0 and each frame went
    through the whole chain about 2400 times. It is in the list now, as the most recently used cache.
  - A cache grew for a loop it could never hold. Every frame of the loop came back after being evicted, which
    counts as proof of reuse, so the cache grew by one slot per frame, the memory limit took slots back, and so on.
    But in an LRU cache a cycle longer than the capacity hits nothing. The ghost list now remembers the capacity and
    the miss count when each frame was evicted: their sum with the misses since then is the capacity the frame would
    have needed (its LRU stack distance; shrinks do not count, so pressure cannot make a cycle look longer). A cache
    grows only if that many frames of its size fit in SetMemoryMax (all of it: the other caches give way).
    Short cycles (up to 16 frames: temporal windows) always grow, so the limit stays soft. In the loop above the
    1080p caches do not grow, the 720x576 QTGMC output holds the 800 frames, and only the resize is computed again.
  - Each frame allocation over the limit took one slot from every cache, dozens of frames for one request. Now it
    takes slots from the least recently used caches only until the request is covered, and not below the slots
    that served hits in a cache's last two shrink windows. If nothing is left to take, memory goes over the limit:
    the frames in flight of a temporal chain may need more than SetMemoryMax, and recomputing them is worse.
  - Allocation started taking cache slots at 85% of SetMemoryMax (a 15% reserve), the growth checks went up to the
    limit: a loop between the two grew and was cut back on every round. One mark now, the limit itself, so the
    caches may fill SetMemoryMax (before they also did, past the 85%, but only by thrashing).
  Play loop of 800 frames, 3rd / 5th round, peak memory: default limit 467 ms / -, 6.4 GB -> 11 / 2.9 ms per frame,
  2.5 GB; SetMemoryMax(1024) 848 ms / -, 6.4 GB -> 11 / 3.3 ms, 680 MB; SetMemoryMax(8000) 16 / 12 ms, 6.8 GB ->
  11 / 3.9 ms, 8.0 GB. 8K (50 MB frames) with Prefetch(8), SetMemoryMax(4096): AvsPmod play loop 28.9 s, 9.4 GB ->
  20 s, 4.1 GB. Same 8K chain with a 28-frame read-ahead (MPC-HC), 6 rounds: SetMemoryMax(6000) 14.4 s -> 14.1 s,
  5.9 GB; 5300 17.7 s -> 17.6 s; 3 rounds at SetMemoryMax(2048) 23 s at 5.2 GB (the uncounted output cache held
  everything) -> 22-24 s at 3.3-3.6 GB (the frames in flight and the read-ahead do not fit in 2 GB, the limit is
  exceeded as little as they need).
  The cache regression set (bookmarks, #270, #379, encodes, QTGMC, MDegrain, Srestore, the
  ScriptClip TDecimate/ChangeFPS switching of doom9 p=2053179 on a 10 minute clip) is unchanged: none of it reaches
  the limit. Existed since 3.4.0 (FrontCache, SetMemoryMax support 2014); the growth part since 3.7.7 development.
- Fix: physical CPU count (AEP_PHYSICAL_CPUS, the default thread count of Prefetch() is that + 1) on Windows builds
  made with MinGW GCC or llvm-mingw (the ARM64 release among them): it was a fixed 4 on any machine, the real count
  was read under MSVC only. MSVC builds used GetLogicalProcessorInformation, which sees the caller's processor group
  only (at most 64 logical CPUs). Now GetLogicalProcessorInformationEx(RelationProcessorCore) for all groups, with
  any compiler, looked up at run time (the old function is the fallback on XP). 8-core CPU: GCC build 4 -> 8.
  Existed since 2016 (GCC builds of the core).
- Fix: physical CPU count on Linux: distinct topology/core_id values were counted, but core_id restarts per
  package (2 sockets x 4 cores gave 4) and, on some ARM SoCs, per cluster (big.LITTLE 4+4 gave 4), maybe per die.
  Now the distinct topology/thread_siblings_list values (the CPUs sharing a core, as the kernel lists them) of the
  online CPUs are counted; only cpuN folders are read. Checked on WSL2 (i7-11700: 8) and on test sysfs trees.
  Existed since 3.6.0.
- Fix: the $PluginFunctions$ list, read by tools such as AVSMeter, split the function names of a plugin whose DLL
  file name contains spaces (e.g. TimeStretch 泳装 ű.dll gave the entries 泳装 and ű_TimeStretch). The space is
  written as _ in the listed name now, so every entry stays one token and the pairs stay aligned. The name
  cannot be called from a script anyway. Existed since 3.7.6.
- Fix: SSRC (Shibatch plugin) leaked memory on every seek: a request that was not the continuation of the previous
  one (backward, or more than 10 seconds forward) created a new resampler without deleting the old one, together
  with its FFT tables and buffers, and the leaked ones were not freed when the script was closed either. It shows
  when two consumers read the same SSRC output at different positions, e.g. an audio visualizer (UltraVisMT) on
  the video side while VirtualDub2 or AVSMeter -av reads the audio: every frame seeks back, about 1.3 MB per frame,
  10 GB Working Set after ~8000 frames in the report (LigH, Doom9). Also: the output buffer was compared in bytes
  instead of samples, so 4x more audio than needed was resampled ahead and moved around; same output, but
  DelayAudio-SSRC(32000)-UltraVisMT-Prefetch(8) at 1280x720 is about 15% quicker now.
  Existed since the SSRC rewrite from the foobar2000 sources (classic AviSynth 2.5, December 2003).
- Fix: SSRC: after a seek the audio was shifted by up to one input sample against a sequential read. The new
  resampler started at floor(start * source_rate / target_rate) minus one second, but the output position was
  taken as exact, so the fraction was lost and the filter phase changed. Error after a seek vs the sequential
  read: -17..-21 dB on music-like test audio (44.1 kHz to 48 and 32 kHz). Now a restart begins on a sample where
  the input and output grids meet (every target_rate/gcd output = source_rate/gcd input samples, e.g. 160 and
  147 for 44100 -> 48000), one second before the request, and skips forward to it. Same filter phase as a
  sequential read: the difference is float rounding only (about -132 dB). Sequential output is unchanged.
  Existed since the SSRC rewrite (classic AviSynth 2.5, December 2003).
- Fix: SSRC: the resampler read uninitialized memory: the filter history at the start of the upsampler input
  buffer (original SSRC used calloc), and the last coefficient row 0 of the polyphase filter in both the upsampler
  and the downsampler (the zeroing loop started from row 1), plus the last element of a downsampler buffer.
  With fast=false the output after a seek differed from run to run, once with values up to 1.6e19. All
  buffers that are read before written are zeroed now; the output is the same on every run.
  Existed since the SSRC rewrite (classic AviSynth 2.5, December 2003).
- Fix: SuperEQ (Shibatch plugin): after the first seek it restarted on every following request. The position
  was advanced by the count of the request (next_sample += count) instead of being set to the end of it, so
  after a seek no request matched the expected position again: every call rebuilt the filter tables of all
  channels and started the filter with an empty history. The restart had no preroll either: the first
  winlen/2 samples (8191-tap filter, about 93 ms at 44.1 kHz) after a seek missed the audio before it.
  Seek vs sequential read, 100 one-second blocks at random positions: -38 dB when a block was read in one
  call, -28 dB when read in calls of 0.1 s. Now a restart begins two filter blocks before the request, on the
  block grid of a sequential read (multiples of 8191 samples from 0), and filters up to it: bit-identical to a
  sequential read. Sequential output is unchanged.
  Existed since SuperEQ was added (classic AviSynth 2.5, 2003).
- Fix: SuperEQ with a settings file of fewer than 18 values: the missing bands had uninitialized gains. They are
  0 dB now. Also an overlapping memcpy (undefined behaviour) when moving the unused output; that code is gone.
  Existed since SuperEQ was added.
- Fix #462 (part 2): autoload of .avsi files with non-ASCII names, e.g. "CleanÁrvíztűrőTükörfúrógép.avsi" or
  "Clean_SC(シーンチェンジフレーム置換).avsi" (report on Doom9). The first #462 fix (3.7.6) made autoload UTF-8, but
  passed the UTF-8 .avsi path to Import without utf8=true, so Import read it as ANSI. On a non-UTF-8 ANSI code page
  (e.g. 1250, 1252) any non-ASCII name failed with "Import: couldn't open"; with a UTF-8 code page (host manifest,
  or the system-wide UTF-8 setting) it worked. Regression since 3.7.6.
  3.7.5 handled names that fit the ANSI code page, but crashed the host on any other (unhandled exception in the
  file name conversion), also when the script did not use that .avsi. Now any name works on any code page.
- Fix: ScriptDir(), ScriptName(), ScriptFile() (and $ScriptDir$, $ScriptName$, $ScriptFile$) and StrFromUtf8 were cut
  short, or had garbage at the end, when the text had non-ASCII characters and the ANSI code page is multibyte.
  Affected: Chinese, Japanese, Korean Windows (ANSI code page 936, 950, 932, 949: DBCS, 1 or 2 bytes per character);
  Windows with "Beta: Use Unicode UTF-8 for worldwide language support" or a host exe with a UTF-8 activeCodePage
  manifest (code page 65001: 1 to 3 bytes per character, so accented letters are enough).
  Reason: the wide (UTF-16) to ANSI conversion sized its buffer as one byte per UTF-16 character, which holds only for
  single-byte code pages (1250, 1252 ...). When the text did not fit, WideCharToMultiByte failed after filling the whole
  buffer, leaving the string cut and without a terminating zero. Now the needed size is asked first
  (WideCharToCodePage in strings.cpp, used by all WideCharToAnsi/Utf8 helpers).
  E.g. ACP 65001, script "C:\Videók\próba.avs": ScriptDir() gave "C:\Videók" (no closing backslash, so
  ScriptDir() + "x.avs" became "C:\Videókx.avs"), ScriptName() "C:\Videók\próba.avx" (the last byte came from
  memory); ScriptFile() "próba.avs" was right only by luck (no terminating zero).
  With Japanese (3 bytes per character in UTF-8) the cut is longer: script "...\テスト漢字ディレクトリ\試験.avs"
  ("test kanji directory\test.avs"): ScriptDir() gave "...\テスト漢", ScriptName() "...\テスト漢字デ",
  ScriptFile() "試験.", StrFromUtf8("テスト漢字") "テス".
  The *Utf8 variants (ScriptDirUtf8 ...) and Import itself were correct.
  Existed since AviSynth+ r2487 (2017, Unicode script names in Import; StrFromUtf8 since r2502).
- Fix: LoadPlugin and plugin autoload: a plugin DLL in a folder with non-ASCII characters (e.g. "C:\Videók\" or
  "C:\Users\Pintér\") failed with "Cannot load file ... Platform returned code 126" on a non-UTF-8 ANSI code page
  (1250, 1252 ...), also with utf8=true. Plugin paths are UTF-8 inside since 3.7.6, but LoadLibraryEx, the DLL
  directory setting and the 32/64 bit check got them through the ANSI Windows API, which read the UTF-8 bytes in the
  ANSI code page ("Videók" became "VideĂłk"). It worked only with a UTF-8 ANSI code page. Now the wide API is used:
  LoadLibraryExW, Get/SetDllDirectoryW, and the 32/64 bit check reads the PE header itself (no imagehlp dependency).
  The DLL search directory is now always set back after loading. It stayed the plugin's folder when the host had
  none set (the usual case); now it becomes "" then, which keeps a host's SetDllDirectory("") (e.g. ffmpeg).
  Regression since 3.7.6; 3.7.5 loaded them by the ANSI path.
- Fix: WriteFile, WriteFileIf, WriteFileStart, WriteFileEnd on Linux/macOS: the file name was made absolute with
  realpath, which fails for a file that does not exist yet; the name then stayed relative. With flush=true (the
  default) the file is reopened at each frame, and by then the current directory is the host's again (Import sets it
  to the script's folder only while the script is parsed), so the lines went to a file in another folder.
  Now std::filesystem::absolute + lexically_normal is used, which does not need the file to exist, and folds "."
  and ".." in the text as GetFullPathName does on Windows (so "nodir/../log.txt" works there too, the folders need
  not exist). An empty or invalid name gives "Write: invalid file name" on both. Windows: GetFullPathName, as
  _fullpath did, but an invalid or too long name was not checked (_fullpath result ignored, the name buffer
  stayed unset); the _MAX_PATH limit is gone.
  Existed since 3.5.0 (Linux support).
- Fix: Import of a script whose full path is exactly 260 characters long, or of a long UNC path, failed with
  "Import: couldn't open". The \\?\ long path prefix was added only above FILENAME_MAX (260) characters, but
  MAX_PATH (260) includes the terminating zero, so 260 needs it too. A UNC path "\\server\share\..." got
  "\\?\\\server\..." instead of "\\?\UNC\server\share\...", so long UNC paths always failed. "\\.\" device paths
  are left as they are. Existed since 3.7.0 (long path support).
- Fix: Linux/macOS/BSD: ListAutoloadDirs listed the system plugin folder twice, and autoload scanned it twice,
  when an LD_LIBRARY_PATH entry was the core's install folder: <entry>/avisynth (added since 3.7.4) is the same as
  CORE_PLUGIN_INSTALL_PATH/avisynth. Loading was not affected (a plugin or .avsi with the same base name is loaded
  once). AddAutoloadDir now keeps every folder once (after the full path is made; case insensitive on Windows):
  added again at the end it is ignored, as the earlier place has the higher priority; added to the front
  (toFront=true) it is moved there. The same covers e.g. HKCU and HKLM PluginDir+ naming one folder on Windows.
  Example: Raspberry Pi 5, core installed to <prefix>, LD_LIBRARY_PATH=<prefix>/lib: <prefix>/lib/avisynth/ was
  listed twice. Reported by the AVSMeter port. Existed since 3.7.4.
- Fix: Windows ARM64 (and MinGW/GCC x86/x64) builds: the USER_CLASSIC_PLUGINS and MACHINE_CLASSIC_PLUGINS macros
  of the default autoload folder list were never expanded, so they stayed as relative folder names:
  ListAutoloadDirs (e.g. AVSMeter64 -avsinfo on Windows on Arm) showed "<current folder>\USER_CLASSIC_PLUGINS\" and
  "<current folder>\MACHINE_CLASSIC_PLUGINS\" instead of the plugins64 folder. Only the *_PLUS_PLUGINS macros were
  handled outside x86/x64 MSVC. Now ARM64 reads them from HKCU/HKLM Software\Avisynth\PluginDir2_5, as the x86/x64
  MSVC builds do (the ARM64 installer sets PluginDir2_5 to plugins64); a missing entry removes the folder. GCC builds
  use PluginDir+GCC only and have no classic plugin folder, there the macros are removed.
  Existed since 3.7.4 (found by AVSMeter).
- Fix: non-Intel builds (aarch64): crash in YUV with alpha to RGB when the bit depth changes, e.g. ConvertToRGB32 from
  10-16 bit or 32 bit float YUVA, or ConvertToPlanarRGBA(bits=8).
- Fix: AVX2 YUV to planar RGB (and RGB to YUV/Y) conversion from 8-16 bit source to 32 bit float output:
  memory overwrite. The "can store 32 floats" check used the source row size, the float destination row
  is 2-4x wider. On narrow clips (e.g. width < 16, or the last 32-pixel block of a row) up to 64 bytes per row
  were written past the row end; on the last row past the end of the plane, overwriting the first row of
  the next plane (seen as random values in B and R row 0). Existed since 3.7.6.
- Fix: Histogram "color2", 10-16 bit limited range, bits below the clip bit depth: rounding moved U or V at the top of
  the range (10 bit, bits=8: 1022 and 1023) to position 256, plotted outside the panel: the row spilled into the next
  plane, or past the end of the frame if the panel is the last row. Clamped now, as the other paths do. Existed since 3.7.6.
- Fix: Subtitle (gdi=true), 10-16 bit, planar and packed RGB as well: base alpha + colour weight can be above 256, so a
  bright background overflowed: 16 bit values wrapped around to dark pixels at text edges, 10-14 bit went above maximum.
  Clamped. At 8 bit the truncation hides it, this stays as is.
- Fix: 32 bit float horizontal resizers, AVX2 and AVX-512: random NaN output pixels near the right edge.
  The "safe zone" (fast, full-width loads) was limited by a too short source read width: e.g. the generic
  kernel reads filter_size (aligned to 8) source floats per target pixel, but checked only 16; the AVX-512
  ks8 transpose kernel reads 8 but checked 4; the AVX-512 permutex kernels (ks4/ks8/ks16, 2s8, 4s4) load a
  32 float window but checked 4 or 8. The over-read values (next row, or past the frame) were multiplied by
  the zero padding coefficients, and 0 * NaN = NaN. So the result depended on memory content and varied from
  run to run, e.g. Spline64Resize(20, 4) of a 64 pixel wide YUV444PS clip. The AVX-512 permutex kernels could
  also read past the end of the source buffer. Now each kernel uses the limit of its real read width.
  Existed since 3.7.6.
- Fix: AVX2 YUV to planar RGB (and RGB to YUV/Y) conversion with 10-14 bit integer output: missing clamp.
  The result was packed with unsigned saturation (0..65535) and then clamped with a signed 16 bit min, so
  values 32768..65535 (negative as signed) passed the max-pixel-value clamp.
  With valid input this happens at 14 bit target only: e.g. YUV444P14 limited, Y=15285, U=V=16181 gave B=32847
  instead of 16383. Out-of-range input (e.g. ConvertBits(truerange=false)) can trigger it at 10-12 bit too.
  SSE2 and C were correct. Existed since 3.7.6.
- Fix: planar RGB to YUV/Y conversion from 32 bit float source to 8-16 bit integer (ConvertToYUV444,
  ConvertToY, ConvertToYUV420/422 ...): the conversion matrix for a float source did not set its integer
  offsets, and the converters (C, SSE2, AVX2) decided full/limited destination range from "offset_out == 0".
  So the range scaling depended on leftover memory: e.g. RGBPS to 10 bit PC.709 gave 913 or 910
  (x1023 or x1020), Rec709 848 or 845, varying from run to run and between C and SIMD.
  The matrix now carries the destination range explicitly and starts from all zero.
  (YUV->RGB from float with limited RGB output was also misread as full range, offset 16/255 rounded to 0.)
  Existed since 3.7.6.
- Fix: ConvertToY with bits, and ConvertToY8: the bit depth of a Y or YUY2 source was not changed: Y10 with
  ConvertToY(bits=16) stayed Y10, YUY2 gave Y8, ConvertToY8 on Y10 gave Y10. ConvertToPlanarGeneric::Create returned
  a Y clip as is, before the bit depth step. Now the same as ConvertToY().ConvertBits(bits). Existed since 3.7.6.
- Fix: ConvertToXXXX with interlaced=true, 4:2:0 involved: uv_height/2 was rounded down, so with e.g. 8x6 YV24 or
  720x486 YUY2 to 4:2:0 the woven chroma had one row less than the output plane, and BitBlt copied that row from
  outside the source frame. Now an error: "height isn't mod4", mod8 when 4:2:0 <-> 4:1:0. This also replaces the
  misleading "SeparateFields: height must be even" and "Resize: Height must be greater than 0" errors.
  Y sources are not affected. zimg (VapourSynth resize), fmtconv and SeparateFields have the same rule.
  Existed since AviSynth 2.6.
  https://github.com/HomeOfAviSynthPlusEvolution/AviSynthPlus-UT/issues/5
- Fix: Overlay and Layer, 32 bit float mask, AVX2: 4:2:2 left-sited vector loop loaded 8 floats instead of 16, so it
  did not get the odd samples of the second half; 4:2:0 left-sited scalar tail read mask samples 4 positions off.
  The float 4:2:0 box and 4:2:2 left-sited kernels in SSE4.1 and AVX2 now use the addition order of C.
  Existed since 3.7.6.
- Fix: Text and Subtitle(gdi=false) on 4:1:0: y not divisible by 4 misplaced the chroma by the remainder.
  Existed since 3.7.6.
- Fix: Histogram "levels", 32 bit float, limited range: the source offset was missing from the luma position: x*255+16,
  so bars were 16 levels too high and levels above 239 piled up in the last bar. The population scale follows the
  largest bar, so the others shrank to 2 pixels. Chroma, RGB and full range were right.
- Fix: Histogram "levels" on YA clips gave a GetPlaneWidthSubsampling error, now works as on greyscale, alpha copied with
  keepsource. "color" and "color2" give the greyscale error message.
- Fix: Expr, YA clips: a single expression string was applied on the alpha plane too. Now alpha is copied, as on YUVA and
  planar RGBA.
- Fix: Expr: x._ColorRange on a clip without this frame property read as 0, which means full range, also on YUV.
  Now it is the default of the clip's format: 0 for RGB, 1 (limited) for the others, as in ConvertBits.
  The same for the new name x._Range, with its own numbers: 1 (full) for RGB, 0 (limited) for the others.
  Other frame properties which are not set still read as 0.
- Fix: Layer(op="Subtract") with YUVA clips: the blend weight is the original overlay alpha, not the inverted
  one. Regression since 3.7.5.r4589. Reported by MeteorRain
- Fix #529: ConvertToYUY2() from alpha sources (planar RGBA, YUVA, YA) failed with a misleading
  "ConvertYV16ToYUY2: Only YV16 is allowed" error. Alpha is now dropped, as with RGB32/RGB64.
  Reported by dartheditous
- Fix #530: AddAlphaPlane() refused greyscale (Y) clips. Now Y gives YA (e.g. Y8 -> YA8, Y32 -> YAS), with
  the default opaque alpha, a mask value, opacity= or a mask clip (Y, or any alpha format, also YA).
  RemoveAlphaPlane() turns YA back into Y. Existed since 3.7.6 (new YA formats).
- Fix: crash at closing a script that uses Prefetch when its clip is also held in a script variable (e.g. "x = last").
  The environment ran the AtExit functions first, while the Prefetch worker threads of that clip could still be
  running. These functions delete the script functions and free filter buffers at exit, e.g. the Levels lookup tables.
  A ScriptClip calling a user function (also one from an .avsi file) then crashed on the deleted function body
  (access violation or "abort() has been called"). Now the AtExit functions run after the variables are cleared and
  the worker threads have ended.
- Fix: Loop on a clip with video and audio, when a frame is not a whole number of samples (48000 Hz at 29.97 fps is
  1601.6 samples per frame, 44100 Hz at 24 fps 1837.5): every pass took the audio length of the looped frames
  rounded down, so the audio slipped against the video in each pass, and the clip came out short. The samples after
  the loop also depended on how the audio was requested: a request reaching past the last pass read on from where
  it was, a request starting after it read from the loop end. Pass k now starts at the audio sample of its first
  frame (start + k * frames), the audio stays within one sample of the video, and the output is the same for any
  request size. Loop(1000, 2, 2) at 29.97 fps, 48000 Hz: the audio ran 0.6 sample early per pass, 600 samples
  (12.5 ms) at the loop end, the clip 599 samples short, and 5000 of 10000 samples read after the loop differed
  between one request and requests of 1000. Loop() (endless): the audio was one frame longer than the video.
  Existed since classic AviSynth.
- Fix: SelectRangeEvery audio (audio=true, the default). A request starting inside a frame, as encoders read in
  blocks that are not frame aligned, took its first piece too long by that offset: up to one frame of audio from the
  skipped frames was played at the start of the next range, and the rest of that request was shifted by the offset.
  When length frames are not a whole number of samples (SelectRangeEvery(10, 3) at 29.97 fps, 48000 Hz: 4804.8),
  each range was rounded down, and the audio drifted 0.8 sample per range against the video, even in one request.
  Now an output sample keeps its distance from the start of its range: range k starts at the sample of output
  frame k * length and reads from the sample of input frame offset + k * every; samples before 0 are silent.
  Test with a source whose sample value is its index, 20 s, every output sample checked against that mapping:
    SelectRangeEvery(10, 3) 25 fps, read in blocks of 1000:       24000 of 288000 samples wrong -> 0
    SelectRangeEvery(7, 2, 5) 25 fps, blocks of 4096:            126976 of 272640 wrong -> 0
    SelectRangeEvery(10, 3) 29.97 fps, one request:              278680 of 288288 wrong (drift) -> 0
  With frames of whole samples, read in one request, the output is unchanged.
  Existed since AviSynth 2.5.5 (audio parameter); 3.7.1 fixed the step to the next range (issue #232), these two
  remained.
- Fix: ConditionalFilter with source1 shorter than source2 (the output is as long as the longer one): when the
  condition was false on a frame past the end of source1, the frame number for source2 was clamped to the length
  of source1, so source2 froze on that frame. E.g. a 10 frame source1, a 20 frame source2, condition false from
  frame 5 on: frames 10-19 were all source2 frame 9. Now source2's own frame, as with show=true, which used the right
  length already. Same length sources (the usual case) are not affected.
  Existed since classic AviSynth (2.5, when the output length became that of the longer source).
- Fix: DeleteFrame with a frame number given more than once, followed by a smaller number, kept a frame:
  DeleteFrame(5, 5, 5, 1) deleted only frame 1 (9 of 10 frames left, now 8). Frame numbers are those of the source
  clip; a frame given more than once is deleted once. DeleteFrame(3, 3, 1) and lists without repeats were right.
  Existed since 2.5.8 (more than one frame number).
- Fix: DeleteFrame and DuplicateFrame with a frame number outside the clip changed the clip anyway: a number past
  the end deleted (duplicated) the last frame, a negative one frame 0, e.g. DeleteFrame(1000) on 100 frames gave 99.
  Such numbers are ignored now, so a generated frame list running past the end deletes nothing by mistake.
  Existed since classic AviSynth.
- Fix: ChangeFPS under Prefetch ran the whole chain before it on one thread at a time: it was registered
  MT_SERIALIZED (for its linear=true read-ahead state), and the serializing lock is held while ChangeFPS asks
  its child for the frame. A Prefetch(8) script with a ChangeFPS anywhere after the heavy filters was as slow as
  without Prefetch. ChangeFPS is MT_NICE_FILTER now; with linear=true it reads ahead only the frames no output
  frame maps to (the dropped ones), so threads do not wait for each other's frames. Played in order on one thread
  the child sees the same requests as before (checked at 1/2, 1/3, 24/30, 1 and 2 times the frame rate).
  1280x720 Expr chain, Prefetch(8), 16 threads, ms per frame:
                                       before   now   (same chain without ChangeFPS: 1.8)
    ChangeFPS(same rate)                10.0    1.7
    ChangeFPS(same rate, linear=false)   9.9    1.7
    ChangeFPS(2x)                        3.9    1.6
    ChangeFPS(1/2)                      18.0    2.7
  Scripts with ChangeFPS in them: Srestore, FrameRateConverter, Mrestore, FixBlendIVTC, NTSC_tools, ASTDR,
  SoftSharpen.
  Note: filters keeping runtime state between frames (Srestore, ScriptClip with global variables) need their
  frames in order, so Prefetch goes before them: QTGMC().Prefetch(8).Srestore(). The ChangeFPS lock did not make
  QTGMC().Srestore().Prefetch(8) right either: 123-137 of 450 frames differed from the single threaded output
  (now 144-160), different in each run. QTGMC().Prefetch(8).Srestore() gives the single threaded output, in
  5.8-7.0 s (PAL Hi8, 450 frames, QTGMC(Preset="Fast"); 16.2 s single threaded).
  Existed since AviSynth+ MT (2014).
- Fix: ResampleAudio, Normalize, GetChannel (GetLeftChannel..), ConvertToMono, MergeChannels, MixAudio and
  EnsureVBRMP3Sync made Prefetch single threaded for the video before them, the same way as ChangeFPS: they were
  MT_SERIALIZED for their audio buffers and state, and that lock is held around GetFrame too, although their video
  is a plain pass-through. E.g. AudioDub(...).QTGMC().ResampleAudio(48000).Prefetch(8) ran QTGMC one thread at a
  time. They are MT_NICE_FILTER now with a lock of their own around GetAudio only: one instance, one audio request
  at a time as before (EnsureVBRMP3Sync still reads linearly), video frames pass without waiting.
  Audio and video identical to the old build, single threaded and with Prefetch(8) (frame and its audio requested
  in turn, as an encoder does; also with Histogram("audiolevels") requesting the audio in GetFrame on the Prefetch
  threads). 1280x720 Expr chain, Prefetch(8), video only, ms per frame, 2 runs (without them: 1.7):
    ResampleAudio(48000)  8.8-10.8 -> 1.7-1.8    Normalize()         9.3-9.7  -> 1.7
    GetChannel(2,1)       9.1      -> 1.7        ConvertToMono()     8.9-10.3 -> 1.8-2.0
    MergeChannels(..)    14.1      -> 2.0        MixAudio(..)        9.2-11.2 -> 1.8-2.4
    EnsureVBRMP3Sync()   10.6-11.4 -> 1.9
  Regression since 3.7.3 (these filters were declared MT_SERIALIZED there).
- Fix: WriteFile, WriteFileIf, WriteFileStart, WriteFileEnd and Compare made Prefetch single threaded for the video
  before them, the same way: MT_SERIALIZED for their expression list, log file, running totals and graph. Now
  MT_NICE_FILTER with a lock of their own from the evaluation (WriteFile) or the running totals (Compare) on; the
  frames and Compare's per-frame differences are made unlocked. Under Prefetch neither the old (MT_SERIALIZED)
  nor the new version gives frames out of order: the video is identical to a single threaded run. Only the order
  of the log lines follows which thread gets there first, as before (1280x720 Expr chain, Prefetch(8), 300 frames:
  the frame number went back 54 times in the WriteFile log, 47 times in the Compare log, with the old build); the
  lines themselves are the same.
  1280x720 Expr chain, Prefetch(8), ms per frame (without them: 1.5-1.8):
    WriteFile("..", "current_frame")                    7.0-7.4 -> 1.8
    WriteFile("..", "current_frame", "AverageLuma()")   6.6-7.4 -> 1.8
    Compare(c, c.Invert(), "", "log.txt")               6.2-7.4 -> 1.8-1.9
    Compare(c, c.Invert(), show_graph=true)            11.0     -> 5.5 (drawing the text stays locked)
  Existed since 3.6.0 (WriteFile), 3.4.0 (Compare).
- Fix: WriteFileEnd ignored its "local" parameter: Create_End passed the arguments in the wrong order, local went to
  the flush flag and local was always true. Now local works (default false, as for WriteFileStart) and flush is
  always true, as documented. Existed since 3.6.0.

Bugfixes, accuracy: rounding, limited range levels:
  Output changes by a rounding step; the values now match ConvertBits and the other paths.
- Fix: Tweak: integer results are rounded on all paths. realcalc=true, chroma at 12-16 bit and chroma from the lookup
  table without dither truncated: chroma was biased low, realcalc=true luma could differ from the lookup table.
  Output changes by up to 1 at these paths.
- Fix: Expr cmin, scale_inputs="floatUV", 8-16 bit clips: it was half a step too high and rounded up, 17 instead of
  16 at 8 bit, 65 instead of 64 at 10 bit. Existed since 3.5.0 (2020).
- Fix: Histogram "classic", 32 bit float, limited range, bits above 8: position was x*(2^bits-1) instead of x*255<<(bits-8).
- AmplifydB: 10^(dB/20) in double from the double script value (was powf on float): the factor can change by one
  float step. AmplifydB(-peak_db) with an AudioStats value now gives exactly 1.0 peak
  (was 0.99999994 or 1.00000012, the latter clipped when converted to integer).
- Fix: Amplify, AmplifydB, Normalize, MixAudio: the factor is kept in double, each sample is multiplied in
  double and rounded once (half up, as before), integer results saturated. Was: 16/32 bit integer audio used a
  17 bit fixed point factor int(factor*131072+0.5), sample*factor>>17 (plus a 32 bit MSVC inline asm copy),
  float audio a float factor (two roundings).
  - 32 bit integer: the factor was exact to 1/131072 only, a gain error: Amplify(0.7) of a full scale sine was off
    by up to 6488 LSB (gain 0.99999564), AmplifydB(-80) by 0.07 dB. 24 bit sources come as 32 bit integer from
    the FFmpeg based source filters (FLAC, PCM, TrueHD), so this path is common.
  - a factor of 16384 (+84 dB) or more overflowed the fixed point int: inverted, clipped garbage.
  - a factor below 1/262144 (about -108 dB) became 0: silence.
  - 16 bit integer and float: output changes by up to one step (1 LSB or one float step).
  Now each sample is sample * factor computed in double, rounded half up; a product within about 1e-11
  (16 bit) or 5e-7 (32 bit) below a .5 tie rounds up too, as the decimal value does: 5 * 0.7 gives 4.
  The multiply and the offset add are kept apart by the clamp, so no compiler fuses them into an FMA (GCC
  contracts by default, aarch64 C code too; MSVC /fp:contract): the same output on every CPU and compiler.
  New AVX2 and NEON code for Amplify, AmplifydB and Normalize (filters/intel/amplify_avx2.cpp,
  filters/aarch64/amplify_neon.cpp), same output as C.
  Speed, AVSMeter -audio, 20 Amplify on 8 channels, 10 minutes, seconds, old -> new:
    MSVC x64:      16 bit 5.4 -> 1.2, 32 bit 5.8 -> 2.0, float 2.1 -> 0.8 (C path: 5.9, 5.6, 1.0)
    GCC 15 Linux:  16 bit 4.0 -> 1.2, 32 bit 3.8 -> 1.9, float 0.9 -> 0.8 (C path: 3.8, 5.1, 1.6)
    RPi 5 (A76), GCC 14: 16 bit 3.1 -> 5.6, 32 bit 4.9 -> 4.9, float 2.2 -> 2.0 (C path: 6.7, 7.6, 2.2)
  Without AVX2 the double math costs up to 2x (GCC 32 bit and float), well below 1 ms per second of audio.
  NEON has two double lanes only, against the old fixed point's integer pipes: 16 bit stays slower there.
  MixAudio has no SIMD code.
  Existed since classic AviSynth.
- Fix: Histogram("audiolevels"): RMS level: the mean square of the 16 bit samples was an integer division, rounded down
  before the log: too low near silence, e.g. a mean square of 0.6 showed -96 dB (the "no signal" value) instead of
  -92.5 dB. Now in double. dB values are 10*log10(x^2/32768^2), the same formula as AmplifydB; the
  truncated 8.685889638 (20/ln 10) constant is gone. Full scale shows 0.00dB instead of -0.00dB.
- Fix: Subtitle (gdi=true), 10-16 bit YUV: the colour addends of the text have a *256.99 scale (right for the 8 bit >>8,
  right for full range RGB, 255 is 65535), so limited range got Y*257: 16 bit white 60393 instead of 60160, neutral U
  32895 instead of 32768. Now they are scaled back to a plain shift, exact at full coverage for all 8 bit levels.
  8 bit and RGB 10-16 bit output is not changed, apart from the next point.
- Fix: Subtitle (gdi=true), 32 bit float: chroma subtracted 0.5 from 128/255, neutral chroma was 0.0019 (half an 8 bit
  step). The addends are now scaled to level/255: Y follows ConvertBits, RGB white is 1.0 (was 0.99995).
- Fix: Tweak, 32 bit float: dither was not centred. dither_strength is /65536 there (one 16 bit step of amplitude,
  this part is right), but the -1 of the integer bias formula stayed unscaled, so luma got +0.00195 (half an 8 bit step),
  chroma +0.00012. Now the bias is -(N-1)*dither_strength/2, N=256 for luma, 16 for chroma. Existed since r2290.
  https://github.com/HomeOfAviSynthPlusEvolution/AviSynthPlus-UT/issues/53
- Fix: Tweak, 32 bit float: coring limits were 16/256 and 235/256, bright was /256. Tweak() turned 235 into 234.08 and
  16 into 15.94 (in 8 bit steps); bright=128 gave 0.5 less. Now they follow the limited range rule. Existed since r2290.
- Fix: Limiter(show="chroma"), 32 bit float: U or V exactly 16 or 240 from ConvertBits was marked as out of range.
- Fix: YToUV without Y clip, 32 bit float: the grey Y plane was 126/256. The value now comes from the common bit
  depth conversion constants (8 bit limited range to the actual bit depth, like ConvertBits), which gives 126/255.
  10-16 bits stay 126 << (bits-8). Existed since AviSynth+ r2487.
- Planar YUV <-> RGB matrix conversions with 32 bit float target (bits=32) from an 8-16 bit source: always the float
  workflow (C, SSE2, AVX2), the same as quality=true; before, the integer matrix was used and only its result was
  converted to float. One algorithm instead of a special integer path: more exact, the integer coefficient rounding
  is gone, e.g. 709 limited white to RGB: 1.0 (was 1.0000389 at 8 bit, 0.9999528 at 14 bit), full RGB white to
  limited Y: 235/255 exactly. Output changes up to 7.5e-5 (0.02 of an 8 bit step). quality=false and quality=true
  are now identical for float targets. Not slower: SIMD within noise, the C path 40-50% faster.
- Fix: 16 bit planar RGB to YUV/Y with float output: the integer matrix sum overflowed int32 for limited range RGB
  input (_Range=0) to full range output, where the coefficients are scaled by 255/219: values above nominal white
  wrapped around, e.g. RGB 65535 gave Y -0.904 instead of 1.096 (SIMD; C was right with int64). Fixed by the
  float workflow above (16 bit RGB -> YUV/Y with integer output already used it for the same overflow reason).
- Fix: the XP installer never installed its Visual C++ redistributable (14.27). The installer copied the files under
  their versioned names (VC_redist_14.27.29114.0 x86/x64) while the [Run] section started VC_redist.x86.exe and
  VC_redist.x64.exe, and IncludeVcRedist() returned true only when WITH_VC_REDIST (the modern redistributable) was
  defined, not with WITH_VC_REDIST_XP. On an XP without the runtime, AviSynth+ did not start ("MSVCP140.dll was not
  found"). Now the files get the started names (DestName) and the XP define enables them. Tested on a clean
  Windows XP SP3. Existed in the 3.7.6 XP installer.

Bugfixes, same output on every CPU, OS and compiler:
  The C, the x86 SIMD and the aarch64 NEON paths, or two runs of the same script, gave different output. Found by
  comparing them, and by the sanitizer builds (planes left unset kept the content of a reused frame buffer).
- Fix: Expr: % (modulo) in the JIT (x86 SSE2 / AVX2 / AVX-512, aarch64 NEON) was wrong when |x/d| >= 2^24, also
  with the wrong sign and |r| > |d| (e.g. 52435044 % 1.54406011 gave -0.579, fmodf 0.965), and differed from the
  C path. The float quotient is not exact from 2^24 on, and from 2^31 on cvttps2dq overflowed. Now the usual
  case stays one exact step; lanes with a larger quotient (rare: a movemask branch) are reduced in a loop by
  |d| * 2^k, a multiple of |d| with a quotient below 2^24: every round exact, at most 12 rounds for any pair of
  floats, denormal divisors too. Special values as fmodf: d inf gives x (was NaN), x inf or NaN, d 0 or NaN
  give NaN. Checked against fmodf on 25 million pairs (C model) and the JIT against C on 4 million (every x86
  level, NEON under qemu). Existed since % was added (r2574).
- Fix: Tone() (Sine, Square, Triangle, Sawtooth): the samples depended on how the audio was requested. The phase
  was accumulated sample by sample from the start of each request, so one long GetAudio and smaller requests, or
  a seek, gave different last float bits. The phase is now computed from the absolute sample position,
  strictly as in the formula of the Tone documentation. The difference was about 1e-12 at 440 Hz, inaudible,
  but it made the output depend on the read pattern. The output is now deterministic for tests.
  Existed since 2.5.4.
- Fix: Dissolve with overlap 0 (also FadeOut0(0), FadeIn0(0)..): the last audio sample of the first clip was taken
  from the second clip (its sample -1, silence for most sources) when a request covered the switchover, and from the first
  clip otherwise. Now it is always from the first clip. Existed since classic AviSynth.
- Fix: Expr: pow with a negative base, x86 JIT: it gave 2.4e38 on any power which was not a constant 2, 3 or 4. Now it follows
  IEEE 754 as the C paths do: an integer power has a real result (-2 ^ 3 is -8), a fractional power is NaN. Also
  0 ^ 0.25 was 3.3e-10, now 0. Results of a positive base are not changed.
- Fix: Expr: sqrt of a negative number gave NaN instead of 0 when the expression did not run in JIT (aarch64, acos,
  asin, atan in it, SetMaxCPU("none")) or was constant, while x86 JIT gave 0. Now it is 0 on all of them.
- Fix: Limiter with min > max, e.g. Limiter(200, 100, 180, 50, paramscale=true). Not a documented use (the
  filter clamps into a [min, max] range), but the result depended on the CPU: the x86 SIMD paths compute
  min(max(x, min), max), which gives max for every pixel, while the C and the aarch64 NEON compute
  x < min ? min : (x > max ? max : x), which gives min below min and max otherwise.
  On x86 the min > max case now uses the C path, so x86, C and NEON give the same output; min <= max is unchanged.
  Existed since classic AviSynth (8 bit) and since the 10-16 bit Limiter (2016).
- Fix: Expr: a plane with an empty expression (or the alpha plane without an expression) was left unset, its content was
  random, when format changed the bit depth. Now it is converted to the new bit depth as in ConvertBits: Y, U, V as
  limited range, R, G, B and alpha as full range.
- Fix: UToY, VToY, clips with alpha: the alpha plane of the output was left unset, its content was random.
  Now it is opaque.
- Fix: Histogram "classic", "levels", "color", clips with alpha (YUVA, YA, planar RGBA): the alpha plane of the histogram
  area was left unset, its content was random. Also the area under a shorter source in "levels". Now it is opaque.
- Histogram "color2": the alpha plane of the histogram area is opaque, it was 0 in 3.7.6. The panel stays visible
  when the output goes through a filter which uses alpha. Same in all modes.
- Fix: YToUV with YUVA U clip and no Y clip: the output stayed YUVA, but nothing wrote its alpha plane, so it had
  the content of the reused frame buffer. Now fully opaque, like Y is filled with grey in this case.
  Existed since AviSynth+ r2487.

Bugfixes, crash or hang on unusual parameters or input:
  Most of them found by AddressSanitizer (ASan) builds: memory access outside the frame or the buffer, division by zero, endless
  loop. Most need an unusual parameter or input.
- Fix: Layer (Add, Subtract, Mul, Fast) on subsampled YUV with an odd x or y inside the base: the last partial
  chroma column/row read past the overlay's chroma and alpha planes (crash, e.g. YUVA420 32 bit float). Those
  reads now get the overlay's edge samples, as Overlay clamps its mask. Existed since 3.7.6.
- Fix: ArrayAdd, ArrayIns and ArraySet with a new dictionary key past 32767 elements stored a negative array size
  (AVSValue::array_size is a short, the constructor cast the int size): crash at the next use, e.g. ArraySize or
  reading an element. Test builds r5024-r5111: an error ("the array size limit (32767) is reached"); since r5114
  such arrays work (see "Arrays of more than 32767 elements" above). Existed since 3.6.0.
- Fix: TimeStretch with 17-32 audio channels crashed the host (stack buffer overflow, 0xC0000409), with any
  tempo, rate or pitch: SoundTouch's anti-alias filter (FIRFilter::evaluateFilterMulti, the C routine for 3 or
  more channels) summed into a stack array of 16 while SOUNDTOUCH_MAX_CHANNELS is 32. The samples pass the rate
  transposer and its anti-alias filter even at rate 1.0, so only aa=0 avoided it. The
  SoundTouch clone of the release builds (master after 2.3.3, with the 16 -> 32 channel increase) had the limit
  raised but not the array; fixed upstream in SoundTouch 2.4.1, which the release builds use now.
  More than 32 channels: TimeStretch now gives "at most 32 audio channels are supported" before it starts;
  SoundTouch's own error came from inside the constructor and left the buffers allocated.
  Existed since 3.7.4.
- Fix: SSRC: the sample counts were int: a request of more than 2^31 samples (count x channels, e.g. 1.5 hours of
  8 channel 48 kHz audio in one call) overflowed (UB). GetAudio splits a request into pieces of one second now;
  the pieces continue each other, so nothing is computed twice. Also: when the source audio threw an error in the
  middle of a request, the resampler was half fed but the position was not updated, so a retry at the same
  position gave misaligned audio. Now an error marks SSRC for a restart on the next request and clears the
  output history. And the "skip forward instead of restart" window is 10 seconds of output samples (it was
  10 x the source rate, in output units: e.g. 13.8 s at 44.1 -> 32 kHz).
  Existed since the SSRC rewrite (classic AviSynth 2.5, December 2003).
- Fix: ConvertAudio (ConvertAudioToFloat, ConvertAudioTo16bit etc., and the conversions inside other audio
  filters) was a data race: it answers CACHE_GET_MTMODE with its child's answer, and the child is a guarded clip,
  which answers MT_NICE_FILTER. So ConvertAudio ran unlocked in several threads, but kept its temporary buffer
  and the chosen conversion functions in members. Two audio requests at the same time (e.g. two audio
  visualizer instances reading the audio in GetFrame under Prefetch, while the audio cache in front of it is
  off) overwrote each other's samples, and when one call grew the buffer, the other read freed memory. Now the
  buffer is allocated per call and the conversion functions are chosen per call; nothing is shared. Output is
  bit-identical (all 8/16/24/32 bit and float pairs, also the two-stage ones, checked).
  Existed since AviSynth+ MT (2014); the hint was passed on to the child since 2005.
- Fix: audio cache (AvsCache::GetAudio) data race and use-after-free. The cache scores the access pattern and
  switches itself on (revisits) or off (linear reading). The scoring and the switch ran before the lock: one thread
  freed (switch off) or reallocated (switch on) the buffer while another thread, holding the lock, was filling it
  from the child or copying from it. Two readers of the same clip are enough, e.g. an audio visualizer reading the
  audio in GetFrame under Prefetch while the host reads the audio track: one linear, one behind it, so the score
  goes up and down. A two-thread test crashed in every run within 1-5 seconds; now 0 wrong samples in 800k reads.
  The score, the switch and the buffer are changed under the lock now; with the cache off the child is still
  called without the lock. Also: on a cache restart the cached range was set before reading the child, so after
  an error in the source audio the next request in that range got unread data; now it is set after the read.
  Existed since 3.7.3 (audio cache added back from classic AviSynth).
- Fix: LoadPlugin("") and LoadCPlugin("") (an empty file name) terminated the whole program: GetFullPathNameWrapUtf8
  called the throwing std::filesystem::absolute, which throws on an empty path, and nothing caught it. It uses the
  error_code overload now and leaves the name as it is, the caller reports "Cannot load file ''".
  Regression since 3.7.6 (the #462 UTF-8 autoload rework); 3.7.5 gave the error.
- Fix: SegmentedAVISource, SegmentedDirectShowSource: a file name without extension (e.g. "clip") wrote through a NULL
  pointer and crashed the host; a name longer than 259 characters overflowed a stack buffer (strcpy, wsprintf into
  char[260]). Now any length works. "clip" looks for "clip.00" ... "clip.99"; the extension dot is searched in the
  file name only, "C:\my.dir\clip" no longer splits at the folder name.
  SegmentedAVISource(utf8=true): the existence check of the segments used the ANSI API on the UTF-8 name, so a
  non-ASCII name was never found ("no files found!"). Existed since classic AviSynth (crash), r2768 (utf8, 2018).
- Fix: opening a script through Video for Windows (AVIFile, e.g. VirtualDub): the script path was converted to ANSI
  into a char[MAX_PATH] buffer. When the ANSI form did not fit (a path over 259 bytes: a long path, or about 130
  CJK characters on a DBCS code page), WideCharToMultiByte failed after filling the buffer without a terminating
  zero, and lstrlen/lstrcpy read past it. Now the buffer is sized by the converted length. The script itself was
  and is opened by its UTF-8 name. Existed since classic AviSynth.
- Fix: PROGRAMDIR in AddAutoloadDir: the program path was read with GetModuleFileNameW into a fixed buffer of
  AVS_MAX_PATH (1040) characters. A longer path was cut, and on Windows XP left without a terminating zero (the
  memset did not help when the buffer was full). Now the buffer grows until the path fits. Existed since 3.7.6.
  POSIX: CWDChanger (Import) saved the current folder with getcwd(buffer, FILENAME_MAX) into a PATH_MAX buffer, so a
  folder longer than FILENAME_MAX was not set back after Import. Equal on Linux and macOS; smaller on some systems
  (e.g. Haiku). Now the buffer size is used.
- Haiku: PROGRAMDIR in AddAutoloadDir is the program's folder, read with find_path(B_APP_IMAGE_SYMBOL,
  B_FIND_PATH_IMAGE_PATH, ...) (Haiku API, libroot). Haiku had no program path code: the path stayed empty, and the
  folder part was then cut with erase(rfind('/')), which throws std::out_of_range on a path without '/'. That made
  hosts like avs2yuv or FFmpeg fail, so the cut was skipped on Haiku and PROGRAMDIR stayed empty. Now the cut is
  guarded on all systems: a program path which cannot be read gives an empty PROGRAMDIR instead of the exception.
  Haiku: written from the Haiku API reference and headers (FindDirectory.h), not built or tested.
- Fix: AviSynth 2.5 C++ plugins and C plugins before interface version 11 (and C hosts asking for a version below 11):
  GetVar, GetVarDef (C API: avs_get_var, avs_get_var_try) returned a variable holding a 64 bit 'l'ong or 'd'ouble as
  it is. These plugins don't know the two types: their own compiled-in IsInt/IsFloat (avs_is_int/avs_is_float) said no.
  E.g. x = 3000000000, y = Pi(). Now 'i'nt and 'f'loat, the same conversion as for Invoke25/InvokePreV11C results;
  C plugins: array elements at any depth as well, 2.5 plugins: the top level, like Invoke25.
  Done in the compatibility interfaces (GetVar25/GetVarDef25, GetVarPreV11C/GetVarDefPreV11C/GetVarTryPreV11C).
  Existed since 3.7.4.
- Fix: Animate user_fn passed as Func(name) which cannot be called with "stage": the error message crashed the host
  (since 3.7.4; OnCPU/OnCUDA the same, since 3.6.0). A non-number, NaN or infinity result is now an error.
- Animate user_fn: not called for the start and end frames, these use the given arguments. In between the results may
  over- and undershoot, they are not clamped to start..end (3.7.6 clamped them); integers saturate at 64 bit.
- Fix: Animate, linear integer interpolation is exact (128 bit intermediates); it could be one off already within 32 bit.
  Float interpolation is exact for equal start and end values: in 3.7.5 e.g. Tweak endHue=360.0 at both ends came out
  above 360, an error (Doom9 report). A frame range over 2^31 (negative start_frame) overflowed, only theoretical.
- Fix: ConvertFPS with zone (switch mode, YUY2): endless loop in GetFrame when (height + vbi) * new fps < source fps, e.g.
  ConvertFPS(0.01, zone=0) on a 25 fps, 480 line clip: the step of the loop, the target lines per source frame, was 0.
  Now an error, which gives the lowest frame rate. Division by zero (crash) for a 0 fps source, AssumeFPS(0,1), in both
  modes: error. Too high frame rate with zone: the line count did not fit into an int, error with a clear message.
  Existed since classic AviSynth.
- Fix: ApplyRange, Animate without extra arguments: assertion in debug builds (empty array access).
- Fix: RGBAdjust, ColorYUV analyze=true: stack buffer overflow in the text of the statistics on very large float pixel
  values or on only NaN pixels.
- Fix: RGBAdjust analyze=true, planar RGB 32 bit float: crash on NaN pixels, which can come from Expr or from a NaN parameter.
- Fix: ShowFrameNumber, ShowCRC32 scroll=true: division by zero when size is larger than the clip height, which is also
  the default size on a clip less than 24 pixels high.
- Fix: ShowFrameNumber, ShowCRC32: size of 0 or below, NaN or too large never finished. Now an error: it must be between 1
  and 1000000.
- Fix: YToUV accepted clips which do not fit the output frame. BitBlt uses the row size of the source, so wider
  samples wrote past the plane rows, narrower ones left a part of them unset. Now errors: V or Y clip of different
  bit depth, packed or planar RGB; A clip RGB24, RGB48, planar RGB without alpha (G plane was copied) or YUY2.
  Bit depth of A was already compared to Y. RGB32 and RGB64 as A clip work now through an intermediate ExtractA.
  Existed since AviSynth+ r2487.
  https://github.com/HomeOfAviSynthPlusEvolution/AviSynthPlus-UT/issues/8
- Fix: AVX-512 8 and 16 bit horizontal resizers: possible read past the end of the source buffer.
  These permutex kernels load a 128 byte (8 bit) or 64 pixel (16 bit) source window from each pixel group
  start, but the safe-zone limit checked only the first group of each step: 8 bit mpz_ks16 (32 pixels/step)
  and the 2s32 kernels (second window at x+32), 16 bit 4s16 kernels (windows at x+16 and x+48). On the last
  row this could read up to ~120 bytes past the buffer, beyond the guaranteed 64 byte slack. The values were
  never used (output unchanged), but it could fault. Now every window start is checked.
  Existed since 3.7.6.
- Fix: Histogram("audiolevels"): stack overflow (the host crashed) on a low frame rate with a high sample rate or
  many channels. The audio of one frame (rate x channels x 2 bytes / fps) was allocated on the stack; above about
  1 MB, the usual stack size of a Windows program, it overflowed. E.g. 5.1 48 kHz at fps 0.5 (a slide show with
  2 s per image), or 5.1 96 kHz at 1 fps. The buffers are on the heap now.
  Existed since classic AviSynth.
- Fix: ChangeFPS(0) (numerator 0) crashed with an integer division by zero (linear=true, the default); now an
  error, as a 0 denominator. Existed since classic AviSynth.
- Fix: script parser: a name that starts with a digit gave no error: "60fps = 24" set a variable "fps" (seen in a
  script on doom9, p=2050290: "60fps=MBlockFps(...)", then "Prefetch" did not get that clip). The number ended
  at the first character that did not fit, and statements need no separator, so 60 was a statement of its own (its
  value is dropped) and "fps = 24" the next one. The same with "a=3.7.6" (3.7, then .6), "a=1b=2", "$FF_a=3".
  Now a letter, "_" or a second decimal point directly after a number is an error:
    '60fps' is not a valid number, and a name cannot start with a digit
  "60 fps=24" and "a=1 b=2" in one line remain valid. "0xFF", "100L", "1.5f" were errors already ("I don't know what
  'xFF' means"), the message is clearer now. Existed since classic AviSynth.
- Fix: script parser: stack overflow on many function calls nested into each other, f(g(h(...))). Every nested call
  kept two arrays of 1024 elements on the stack (8 KB on x86, 16 KB on x64), nested array indexes one. With a 1 MB
  stack the limit was 118 calls in classic AviSynth 2.6 (x86, a "stack overflow" script error) and 57 on x64, where
  the next one gave "Parse: Unrecognized exception!" or crashed the host without a message. The arrays are sized by
  the real argument count now, on the heap: more than 600 calls on x64.
  Existed since classic AviSynth (the arrays); the crash at least since 3.7.5.
- Fix: Expr, C code path: stack overflow with "pow 3". The optimizer replaces "x 3 pow" by "x dup dup * *",
  which needs one stack element more than the parser counted; the C paths (vector and single pixel) allocate
  their stack by the parsed count and wrote past its end when the pow was at the deepest point of the
  expression: crash or silent memory corruption (found with "x 128 - 3 pow 0.001 *", segmentation fault on
  aarch64). The C path is used on non-x86 CPUs, with optSSE2=false, and when an expression contains asin,
  acos or atan; the x86 JIT was not affected. Existed since AviSynth+ r2542 (2017, pow optimization).

Bugfixes, undefined behaviour, NaN parameters, cosmetics:
  Undefined behaviour (UB): an operation whose result the C++ standard leaves open, e.g. a NaN converted to an
  integer or a shift by 32 bits; the compiler may do anything. Here the result was not used or was the same on the
  tested platforms. Found by UndefinedBehaviorSanitizer (UBSan) builds.
- Fix: resizers (the horizontal pass): a target width that does not fit the chroma subsampling (e.g. 4:1:1 width
  not mod 4) gave "Resize: Planar destination height must be a multiple of 4."; the message says width now.
  Found by the 16 bit float resizer test. Existed since AviSynth+ r1555 (2013, the horizontal resizer rewrite).
- Fix: ResampleAudio (int16 and float paths): the input samples kept from the previous request were moved to the
  start of the buffer with memcpy, although source and destination overlap whenever the request advances by less
  than the kept part ("Assume 32bit separation is okay"). memcpy on overlapping memory is undefined; MSVC's copies
  forward and worked, other C libraries may copy in another order. memmove now. Output unchanged (checked:
  int16 to 48000 and 22050 Hz, float to 32000 Hz). Existed since the ResampleAudio refactor (2005).
- Fix: AudioSamplesFromFrames (used by Trim, AudioDub, BlankClip, AssumeFPS and others): the 64 bit product of
  frames, sample rate and frame rate denominator overflowed on degenerate frame rates. E.g. at 192 kHz with a
  denominator of about 2^30, after about 46 000 frames, the sample positions became garbage or negative. The
  result is now exact, saturated to the 64 bit maximum when it does not fit. Other values are not changed.
  Existed since classic AviSynth.
- Fix: FramesFromAudioSamples (used by several filters, e.g. Trim and Histogram): samples * fps_numerator
  overflowed 64 bits for a large frame rate numerator and many samples (above about 2^31 samples with a numerator
  near 2^32). The result is now exact, saturated to the int range. Other values are not changed.
  Existed since classic AviSynth.
- Fix: the C API helpers avs_audio_samples_from_frames and avs_frames_from_audio_samples in avisynth_c.h had the same
  overflow. They are inline functions, so a plugin gets the fix only when it is rebuilt with the new header.
  Plain C99, no 128 bit integer type. Existed since classic AviSynth.
- Float parameters of the built-in filters which are not a number (NaN) or infinite give an error, when the filter uses them.
- Fix: Normalize on a silent track (peak 0): factor = volume / 0, infinite: float output 0 * inf = NaN, 16 bit
  int(inf * 131072) is undefined. The factor is 1.0 now, the track is left as it is.
- Fix: Normalize, 16 bit: the peak search stopped at the first sample of 32767 or -32767 (an early exit, "full
  scale reached"), but -32768 is larger: e.g. Normalize(0.5) of a full scale square wave gave -0.500015 instead of
  -0.5. It stops only at -32768 now, nothing can exceed that.
- Fix: resizers, Bob, and param1, param2, param3 of the ConvertTo... filters, AddBorders and LetterBox: NaN and Inf
  were accepted, the result was undefined and differed by platform. Now an error, as are src_left, src_top, src_width,
  src_height too large for the resizer.
- Fix: NaN passed the range check of Tweak (startHue, endHue, minSat, maxSat, interp), MaskHS (same without interp),
  Histogram factor, AddAlphaPlane (opacity, mask), ShowSMPTE fps. Now an error.
- Fix: undefined behaviour on 32 bit float clips: 1 << 32 in setup code (Levels, Tweak, MaskHS, Limiter, ColorKeyMask,
  Layer, Invert, BlankClip, AddAlphaPlane, YUV-RGB converters, conditional functions). The shift now runs only up to
  16 bits. Float paths did not use the result, output is unchanged on x86. Histogram "luma" float: left shift of a
  negative value.
- Fix: Format() (and propShow, SetFilterProp JSON output, array output) gave one digit more than needed
  for a few powers of two: 37 of the 2098 double and 3 of the 277 float powers of two. Only the last
  (17th, float: 9th) digit was superfluous, the value always read back exactly.
  e.g. Format("{}", Pow(2.0, -24)): was 5.9604644775390625e-08, now 5.960464477539063e-08
  Below a power of two the representable values are half as far apart, so the nearest decimal can miss the
  narrower lower half interval while the next decimal up reads back. Now that one is tried as well.
- Planar YUV <-> RGB matrix conversions, float workflow (quality=true, full range, 16 bit RGB to YUV/Y, float
  sources): the C path uses the coefficients pre-multiplied by the scale and the summation order of SSE2:
  ((k0*a + offset) + k1*b) + k2*c, instead of (c0*a + c1*b + c2*c)*scale + offset. Without FMA contraction C and
  SSE2/SSE4 are bit identical (x64 GCC, 432 test cases); before, they differed by 1 LSB at rounding ties.
  AVX2 and aarch64 builds (FMA contraction by the compiler) can still differ at ties.
  Why: C vs SIMD comparison tests no longer show these 1 LSB differences.

Optimizations:
- Optimization: ConvertToRGB32, ConvertToRGB24 (and ConvertToRGB giving these) from 8-16 bit planar YUV(A), 4:2:0,
  4:2:2, 4:4:4, 4:1:1, 4:1:0: chroma upsampling, matrix and packing in one filter (ConvertYUVToPackedRGBFused).
  Before: ConvertToYUV444 (a 4:4:4 frame), the matrix (above 8 bits to a planar RGB frame), then packing. Now row by row:
  the horizontally upsampled chroma rows are kept in a small ring, the vertical chroma pass is done inside the matrix
  loop, only the rows in work are in memory.
  Use case: AvsPmod and players convert every shown frame to RGB32.
  - Same output: it uses the coefficients of the resizer (any chromaresample, param1-3, ChromaInPlacement) and the same
    arithmetic in the same order. Checked against the old chain bit by bit on AVX-512, AVX2 and NEON.
  - interlaced=true on 4:2:0: the two fields are converted as two images, each with its own vertical chroma program.
  - AVX2, AVX-512 (BASE) and NEON code for RGB32. RGB24, and limited range RGB from more than 8 bits, work on strips of
    rows with the earlier kernels.
  - Frames of 16 MB and more (2160p RGB32) are written with non-temporal stores (x86).
  - One thread, i7-11700, ms per frame, AVX-512 / AVX2, before -> now:
      2160p YV12 bicubic (default)      10.5 / 16.3 -> 3.9 / 4.9
      2160p YV12 point                  10.5 / 14.4 -> 2.1 / 2.4
      2160p YV16 bicubic                 9.9 / 19.4 -> 3.2 / 3.8
      2160p YV24                         4.8 /  4.5 -> 2.4 / 2.6
      2160p YUV420P10 bicubic           18.6 / 22.4 -> 5.0 / 6.8
      2160p YV12 bicubic, RGB24         10.8 / 15.2 -> 8.6 / 8.8
      1080p YV12 bicubic                 2.2 /  3.6 -> 0.95 / 1.2
      1080p YV12 bicubic, interlaced     2.3 /  3.5 -> 0.95 / 1.2
    Raspberry Pi 5, 2160p, fps: YV12 bicubic 17.4 -> 32.2, point 19.3 -> 58.8, YUV420P10 bicubic 13.0 -> 26.3.
  - Not covered, the earlier chain: 16 and 32 bit float sources, 4:4:0, quality=true, x86 CPUs without AVX2.
- Optimization: frame allocation near the SetMemoryMax limit (GetNewFrame): the caches are shrunk, then a frame
  buffer released by them is reused, then the other unused buffers are freed. Before, ShrinkCache freed every unused
  buffer of the device first (free threshold 0 on CPU), also those of the requested size, so the reuse step found
  nothing and a new buffer was allocated: a free + malloc for every frame while at the limit.
- Optimization: autoloading plugins: the function list $PluginFunctions$ is published once at the end of the autoload
  instead of being saved again after each function. Its memory and time grew with the square of the number of
  functions (1332 names of a plugin set: 26 MB and 0.04 s, now 1 MB and 0.005 s). The list is the same.
- Optimization: Text and Subtitle(gdi=false): non-fading luma loops skip empty bitmap bytes; chroma walks only the
  set bits of the bitmap, without branching on them; rectangle weights are computed once per column.
  About 20-35% quicker without halo and fading (19 lines of text, frame copies excluded).
- Optimization: Subtitle (gdi=true) on subsampled formats and YUY2: the chroma mask rows (base alpha, U, V
  filtered with the chroma placement kernel) are prepared once after the text is rendered and kept for the
  following frames, instead of being prepared again on every frame over the full frame width. Output is the same
  (bit-identical in 258 cases: all formats, placements, halo, edges; C, SSE4.1, AVX2). Three Subtitles on
  1080p YV12: 0.44 -> 0.29 ms per frame; a large two-line subtitle 5-25% quicker.
- Optimization: SSE2 emulation of the SSE4.1 _mm_min_epu16 / _mm_max_epu16 (used without SSE4.1 by Limiter,
  Blur/Sharpen and the 10-14 bit resizers): 2 instructions (saturating subtract trick) instead of 5
  (compare + blend). The pack + clamp-to-limit helpers in avs_simd_c.h (MSVC SSE2 build, e.g. the C resizer):
  min against the biased limit right after the biased signed pack, 5 instructions instead of 9. Output is unchanged.
- Optimization: planar YUV <-> RGB matrix conversions, C path, exact 16 bit integer workflow (16 bit YUV to RGB/YUV,
  also to 10-14 bit and to float): int32 instead of int64, with the pivot of the SSE2/AVX2 paths: the luma/RGB input
  is moved to the signed range (pixel - 32768), (32768 + offset_in) * coefficient is added to the rounder constant.
  The C path is the main one on aarch64: Clang (21, 22) left the int64 loop scalar, GCC (12, 15) used 2 x 64 bit
  lanes; now both use 4 x 32 bit lanes. Output is unchanged (old C vs new C bit identical; 0 / 32768 / 65535 edge
  values in all planes, 8 matrices, 16 bit to 8-16 bit and float).

Documentation:
- LoadVFAPIPlugin (VFAPI/TMPGEnc import plugins, e.g. QTReader) is marked as removed everywhere: it is not part of
  AviSynth+ (the VFAPIFilter plugin was split off and its build disabled when the plugin management was rewritten).
  syntax.rst, syntax_plugins.rst, syntax_sections.rst, importing_media.rst, faq_loading_clips.rst, faq.rst.
- New: contributing/release_full_build.rst, the full Windows release build (make_release.bat): installers,
  files-only pack, PDB files and checksums in one run, dependencies from pinned sources, version bump and tagging order.
- Resize, UserDefined2Resize: link to the external command line tool SincDownsizeCoeffs by DTL (MIT license, C++17
  source, https://github.com/DTL2020/SincDownsizeCoeffs/releases), which computes b, c and s for different use
  cases. Input: a mode (1 to 4), the downsize ratio and the overshoot of the source in percent, measured on the
  source upsampled with SincResize to 2x or more. Doom9: https://forum.doom9.org/showthread.php?p=2052516#post2052516
- New: "Script encoding (UTF-8 with BOM)" in the syntax page: what a BOM script changes, before/after tables,
  notes for hosts and plugin authors.
  https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/syntax/syntax.html#syntax-script-encoding
- Updated for UTF-8 scripts with BOM:
  Import: https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/import.html
  Eval, Import: https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/syntax/syntax_internal_functions_control.html
  ScriptName, ScriptFile, ScriptDir (and the Utf8 variants, now documented):
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/syntax/syntax_internal_functions_script.html
  API V14.2: https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/FilterSDK/FilterSDK.html#what-s-new-in-the-api-v14
  C API loader has_at_least_v14_2: https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/FilterSDK/C_api.html
  WriteFile (utf8, and local, documented now):
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/write.html
  ConditionalReader (utf8, local): https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/conditionalreader.html
  utf8 parameter: https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/compare.html
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/syntax/syntax_internal_functions_debug.html (SetLogParams)
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/imagewriter.html
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/imagesource.html
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/supereq.html
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/directshowsource.html (logfile)

20261025 3.7.6.r4909
--------------------
** RELEASE **

20261024 3.7.5.rXXXX (pre 3.7.6)
--------------------------------
- ResampleAudio: fix signed overflow in the dtbe (creep error) scale
  Reported by MeteorRain (Doom9)
- Fix: Expr: the jitasm Backend constructor called memset on a NULL buffer with size 0 (UB).
  Reported by MeteorRain
- Fix: aarch64 Linux/BSD: SVE2.1 was never detected. Reported by MeteorRain
- Fix: Expr JIT (x86/x64): the executable code blocks were never freed on Linux/macOS/BSD (munmap with size 0),
  mmap failed on FreeBSD (fd 0 instead of -1 for MAP_ANON), allocation failures were not checked
  (now an error message instead of a crash). Reported by MeteorRain
- Fix: Linux/BSD: crash when loading any C++ plugin into a host that links libavisynth directly (not via
  dlopen RTLD_LOCAL): the plugin's own AVS_linkage bound to the core's read-only AVS_linkage, then the plugin's
  store in AvisynthPluginInit3 wrote to read-only memory. The core's AVS_linkage is not const on POSIX anymore,
  existing plugin binaries work without a rebuild. Reported by MeteorRain
- Fix: Linux/macOS/BSD: an autoload plugin which cannot be loaded (e.g. a missing dependency, like ImageSeq without
  DevIL) made the whole autoload fail, and with it LoadPlugin of any other plugin. Now it is skipped like on Windows;
  an explicit LoadPlugin of it still reports the reason. Reported by MysteryX
- Fix: C plugins on 3.7.4 and 3.7.5: a script call could run another function of the same plugin. It happened
  when several functions were registered with the same user_data, e.g. NULL (masktools' C port hit it).
  The cache of SaveString compared the stored registrations only up to their first zero byte.
  Only Windows builds made with MSVC or clang-cl (the official ones): the C++ library of the other builds
  (MinGW, Linux, macOS) compares the full hash first. Commit 8a4edc62; its message says "theoretical", it is not.
- Fix: escaped strings ending with an escaped backslash, e.g. e"C:\\Temp\\" or e"\\", gave "missing closing
  quotation mark": a quotation mark after \\ was taken as an escaped one. Now it is escaped only after an odd
  number of backslashes.

20261023 3.7.5.r4896 (pre 3.7.6)
--------------------------------
- Optimization: aarch64 NEON packed RGB24 <-> RGB32 and RGB48 <-> RGB64 conversion (vld3/vst4 and
  vld4/vst3 de-interleaving), the C versions stayed scalar with GCC -O3. Bit-identical to C.
- Optimization: aarch64 NEON direct 8 bit YV24 -> packed RGB24/RGB32 (ConvertToRGB24/32 from 8 bit YUV,
  the legacy 13 bit integer matrix path), YUVA alpha to RGB32 as well. Bit-identical to C.
  The packed RGB -> YUV direction was already vectorized by GCC -O3.
- Optimization: aarch64 NEON Blur/Sharpen horizontal pass, planar 8, 10-16 bit and 32 bit float, in-place like C,
  any width. Bit-identical to C (float: fused like GCC contracts the C expression). The vertical pass was
  already vectorized by GCC -O3. Differs from the Intel paths: 10-14 bit is computed in 16 bit lanes like 8 bit
  (only 16 bit needs 32 bit lanes), every pixel is loaded once (neighbours from registers, no overlapping
  reloads), and the last full block is SIMD at any width, only width % vector size remains per pixel.
- Optimization: aarch64 NEON TemporalSoften, planar and packed RGB32/64, 8, 10-16 bit and 32 bit float (no float
  SIMD on x86). Bit-identical to C. The scene change SAD was already vectorized by GCC -O3.
- Optimization: aarch64 NEON ConvertBits ordered dither (dither=0), 8-16 bit to 8-16 bit, any dither_bits,
  fulls/fulld range conversion, any width. Bit-identical to C.
- Optimization: aarch64 NEON Limiter, planar 8, 10-16 bit and 32 bit float, any width. Bit-identical to C,
  also for min > max and for -0.0 / NaN float pixels (compare + select where a min/max chain would differ).
- Optimization: aarch64 NEON mask row preparation for subsampled chroma (Overlay/Layer/Merge masked blend, 8-16 bit):
  all 13 mask placement kernels (4:2:0, 4:2:2, 4:1:1, 4:1:0, 4:4:0; center, MPEG2, top-left), with and
  without baked opacity. Bit-identical to C. Float 4:2:0/4:1:1 center averages add in the C order (bit-identical).
- Optimization: aarch64 planar YUV <-> planar RGB / Y matrix conversions: the C path is now vectorized by GCC
  (#pragma GCC ivdep on the pixel loop). With 3 source and 3 destination planes GCC gave up on the runtime alias
  checks, so only RGB -> Y was vectorized before. Output unchanged.
- Optimization: aarch64 planar YUV 4:4:4 <-> planar RGB matrix conversions: NEON code (convert_planar_yuvrgb_neon.cpp)
  instead of the vectorized C: 8-16 bit and 32 bit float, also with a bit depth change. Same output as C (1388 cases
  with GCC under qemu).
  Mainly quicker by how it writes: a step computes all its pixels, then each of the three planes gets a whole 64
  byte line (16 bit and float output). The integer matrix multiplies 16 x 16 -> 32 bit, without widening the
  samples first.
  Raspberry Pi 5, 1080p, one thread, GCC, fps before -> now, YUV to RGB / RGB to YUV:
      8 bit                             187 -> 359 / 194 -> 362
      10 bit                            172 -> 354 / 176 -> 354
      16 bit                            171 -> 353 / 187 -> 210 (RGB to YUV is always the float matrix)
      10 to 8 bit                       194 -> 234 / 194 -> 330 (YUV to full range RGB is the float matrix)
      10 to 8 bit, limited range RGB    188 -> 329
  Float output: from the same speed to twice as quick, depending on the buffer addresses.
- Optimization: aarch64 NEON horizontal resizer, planar 8, 10-16 bit, any kernel size (generic, like the AVX2
  generic): per output pixel vmlal_s16 over 8 taps, vpaddq_s32 sums. Bit-identical to C. GCC compiled the C
  (SIMD-C) version into scalar loads and multiplies on aarch64.
- Resizers, C path, exact 16 bit horizontal: the 4-tap step of the kernel rest uses the signed pivot like the others.
- Optimization: aarch64 NEON horizontal resizer, planar 32 bit float, any kernel size: 4 output pixels at once
  (independent fma chains), horizontal sums after a 4x4 transpose in the C order. Bit-identical to C.
- Optimization: aarch64 NEON vertical resizer, planar 8, 10-16 bit and 32 bit float: 16 pixels per step,
  taps in an even and an odd chain (float: fused, in the C order). Bit-identical to C. GCC compiled the C
  version into per-pixel lane loads (8-16 bit) and accumulators kept in memory (float) on aarch64.
- Build: Clang (and clang-cl) NEON builds use -ffp-contract=fast, like GCC by default: a*b+c is fused across
  the SIMD-C operator calls too, so the C and NEON float paths give the same results with GCC and Clang.
- Optimization: aarch64 Layer C path, planar RGB mul / lighten / darken and YUV lighten / darken: vectorized by GCC
  (#pragma GCC ivdep on the pixel loop; too many planes for its runtime alias checks). 8 bit and float mul,
  float lighten / darken without mask. Output unchanged.
- Optimization: aarch64 NEON Layer, planar RGB(A) and YUV(A): mul and YUV mulovr 10-16 bit, lighten / darken
  10-16 bit and 32 bit float. NEON row kernels in the C templates (16 bit magic division by vmull_u32); 8 bit and
  float mul / mulovr stay on the GCC/Clang vectorized C. YUV lighten / darken and mulovr use the NEON mask row
  preparation. Bit-identical to C.
- Optimization: aarch64 NEON ExtractR/G/B/A and PlaneToY("R"/"G"/"B"/"A") from packed RGB24/32/48/64:
  de-interleaving loads (vld3/vld4), 16 (8 bit) or 8 (16 bit) pixels per step.
- Optimization: aarch64 ShowRed/Green/Blue/Alpha from packed RGB32/64 to planar RGBA: the C path is vectorized
  by GCC (#pragma GCC ivdep; 4 destination planes were too many for its runtime alias checks). The other
  ShowXxx paths were already vectorized (GCC/Clang). Output unchanged.
- Optimization: aarch64 NEON plane sum and SAD for the runtime functions (AverageLuma & co., LumaDifference,
  RGBDifference, YDifferenceFromPrevious/ToNext & co.) and the TemporalSoften scene change detection, 8-16 bit:
  vpadal / vabd / vabal, two accumulators, alpha of packed RGB32/64 masked. Same integer totals as C.
- Optimization: aarch64 8 bit plane sum and SAD (the same functions) with UDOT, used when the CPU has the
  dot product extension (CPUF_ARM_DOTPROD, SetMaxCPU "dotprod"); _dp.cpp modules. Same integer totals as C.
- Build: aarch64 dot product modules (*_dp.cpp) are compiled with -march=armv8.2-a+dotprod (MSVC /arch:armv8.2):
  FEAT_DotProd is an Armv8.2 extension, and GCC 11/12 do not provide vdotq_u32 for armv8.1-a+dotprod.
- Optimization: Windows ARM64 text overlay (Subtitle, ShowFrameNumber, Info, ...: GDI antialiaser): NEON
  GetAlphaRect (the SSE4.1 pair: 8-column quick-exit, vcnt popcount) and NEON mask row preparation for
  subsampled formats. Same result as the scalar code.
- Optimization: planar RGB(A) <-> packed RGB24/32/48/64 C path: local plane pointers, the 8 bit loops are now
  vectorized by GCC and Clang (aarch64: ld3/ld4/st3/st4). A char store could alias the plane pointer array,
  the pointers were reloaded per pixel. Output unchanged.
- Optimization: aarch64 Overlay mode="add"/"subtract"/"difference"/"exclusion"/"softlight"/"hardlight" with mask,
  and Layer planar RGB "add" C path (no alpha, use_chroma=false, float): vectorized by GCC (#pragma GCC ivdep;
  too many planes for its runtime alias checks). Output unchanged.
- Optimization: Overlay mode="darken"/"lighten" 10-16 bit (and 8 bit C path), Overlay mode="add"/"subtract"
  32 bit float: the C path is vectorized by GCC (aarch64 and x86). Branchless rewrite; GCC kept the conditional
  parts as control flow (its default -ftrapping-math). Clang already vectorized them. Output unchanged.
- Optimization: Tweak hue/saturation (no hue/saturation range, no dither) 10-16 bit, 32 bit float and 8 bit realcalc:
  the C path is vectorized by GCC (x64: 1.3x-2.4x); the "all pixels" case is now a template parameter.
  aarch64 Levels 32 bit float (no gamma, no dither): vectorized by GCC; coring is a template parameter.
  On aarch64 the float and 16 bit results can differ from the earlier
  version in the last bit: multiply-adds are fused differently in the vectorized code.
- Optimization: ColorKeyMask planar RGBA (8-16 bit, float) and packed RGB32/RGB64 C path: branchless, vectorized
  by GCC and Clang (float: GCC only). x64 planar 8 bit 2.3x, 16 bit 1.3x-2x, float 1.2x.
  New SSE2 RGB64 version (x64 1.15x-1.25x). Output unchanged.
- Fix: Compare 16 bit (planar and RGB48/RGB64): the sum of squared differences (PSNR) overflowed for pixel
  differences above 46340, e.g. PSNR was nan for black vs. white. The result depended on the compiler.
- Optimization: Compare RGB24/32/48/64 and YUY2 C path: vectorized by GCC and Clang (compile time component
  step, row sums in locals). x64 C: RGB32 2.2x, RGB64 1.3x, RGB24/48 1.15x-1.2x. Output unchanged.
- Optimization: aarch64 Overlay mode="multiply" with mask: the C path is vectorized by GCC (#pragma GCC ivdep;
  7 planes were too many for its runtime alias checks). Clang already vectorized it. Output unchanged.
- Optimization: ExtractR/G/B and PlaneToY("R"/"G"/"B") from RGB24/48: SSSE3 path for CPUs without AVX2 and for
  rows narrower than the AVX2 minimum (32 / 16 pixels): 1.4x (RGB48) - 3.3x (RGB24) vs. the C path.
- Overlay: removed the unused internal 4:2:0/4:2:2 <-> 4:4:4 converters (444convert, C/SSE2/AVX2);
  Overlay converts through ConvertToYUV444 with the chroma placement since the placement-aware rework.
- Fix: SetMaxCPU limited the CPU flags of the whole process until the DLL was unloaded: a script reload
  in VirtualDub, with a new ScriptEnvironment, kept the earlier limit (#440). Since 3d7c1a8e (2025-05)
  the limit is stored per ScriptEnvironment; now documented, and the unused singleton setter removed.
  Existed since 3.6.0.
- SetMaxCPU: a limit only switches features off: "avx512fast" and "avx512base" keep the AVX-512
  features of the group which are present (after an earlier "avx2" limit, or on a CPU without them,
  none). ARM64: "neon" (NEON without extensions) and "none" switch off i8mm as well; i8mm stays
  independent of the dotprod/sve2/sve2.1 limits (no strict ARM level hierarchy), use "i8mm-".
  The error message lists i8mm and sve2.1.
  Documented the environment lifetime and the '+' behavior.
- Fix: String() and everything formatted by env->Sprintf on Linux, macOS, BSD and MinGW builds with
  UCRT: '.' decimal point regardless of the process locale. Windows MSVC builds did so since 2016
  (_l functions); the others used plain vsnprintf, so when a host or plugin switched the locale to a
  decimal comma one (setlocale, e.g. Qt or GTK on Linux), String(3.5) gave "3,500000".
  The new Format specifications ({:.2f}) go through the same formatting.
  New helper vsprintf_c: MSVC and UCRT: _vsnprintf_l with a "C" numeric locale; POSIX: uselocale,
  which is per thread, unlike setlocale (tested on Linux under hu_HU.UTF-8, another thread kept its ',').
  MinGW builds with the old msvcrt.dll keep following the locale: its _vsnprintf_l formats differently
  (3 digit exponent, 1e+020) and it has no per-thread locale.
- Fix: Value(), ConditionalReader float values, GeneralConvolution matrix: the decimal point is always '.'.
  They followed the C locale of the process (strtod, sscanf, atof): with the default "C" locale no
  difference, but when a host or plugin switched it to a decimal comma one (setlocale, e.g. Qt or GTK
  hosts on Linux), the '.' stopped the number. Under such a locale (all releases, tested r2294 .. 3.7.5):
  Value("3.5") gave 3, Value("-1.25e2") gave -1, a ConditionalReader float 1.75 gave 1,
  GeneralConvolution(matrix="0 0 0 0 0.5 0 0 0 0") on a 32 bit float clip gave black.
  Now parsed like the script tokenizer, independent of the locale. Hex, inf, nan as before.
  Existed since classic AviSynth.
- C API avs_create_script_environment: a refused request (version newer than the AviSynth, e.g. 15 on
  V14) is reported by avs_get_error: "avs_create_script_environment: requested interface version is
  newer than this AviSynth". Until now the wrapper held no environment and no error, any call through
  it crashed. The wrapper is still non-NULL, delete it with avs_delete_script_environment.
  avisynth_c_loader.h's avs_library_env_failed checks avs_get_error first, the NULL core pointer for
  older versions.
- Fix: C plugins without avisynth_c_plugin_init2 (pre-V11): avs_invoke called inside
  avisynth_c_plugin_init returned unconverted double and long (int64) values, e.g. Eval("Pi()") gave
  'd' 3.1415926535897931, now 'f' 3.1415927410125732. The init gets the same pre-V11 environment as
  the plugin's functions. Existed since 3.7.4.
- Fix: C plugins without avisynth_c_plugin_init2 (pre-V11) got unconverted double and long (int64)
  values in three cases; an old avisynth_c.h does not know these types (its inline avs_is_float sees
  'i' and 'f' only). Now converted to float and 32 bit int, like the top-level filter arguments were:
  - function called at runtime, e.g. LdrTest(1.0/3) inside ScriptClip got 'd' 0.33333333333333331,
    now 'f' 0.3333333432674408; LdrTest(4294967297) got 'l', now 'i' 1
  - array arguments, at any depth: LdrTest([[[4294967297]]]) element was 'l', now 'i'
  - array results of avs_invoke: Eval("[[1.0/3]]") element was 'd', now 'f'
    (also for C hosts which requested a version below 11 in avs_create_script_environment)
  AviSynth 2.5 C++ plugins: top-level arguments are now converted at runtime as well.
  Existed since 3.7.4.
- Optimization (under the hood, no visible change): filter construction copies the function arguments
  (deep copy of arrays) once instead of twice, for 2.5 and pre-V11 C plugins once instead of three times;
  the 64 bit conversion is in place. Matters only for big (nested) array arguments.
- C API dynamic loading: new header avisynth_c_loader.h (Windows, Linux, macOS, ...), replaces the
  Windows-only loader of avisynth_c.h. Loads all C API functions, those missing from an older AviSynth
  are NULL; each is commented with the interface version from which it is reliably usable.
  avs_library_create_script_environment (hosts) and avs_library_detect_plugin_env (plugins) fill the
  interface version, has_at_least_v8 .. _v14 feature steps and has_64bit_values.
  Removed from avisynth_c.h: the old avs_load_library, AVS26_FALLBACK_SIMULATION, EXTERNAL_AVS_C_API_LOADER.
  See https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/FilterSDK/C_api.html
- avisynth_c.h: list of API functions fixed later than they appeared, with the interface version
  of the fix (frame properties: V9, avs_prop_get_data, avs_new_video_frame_p: V9.1, avs_prop_get_clip: V14...).
- Fix: runtime functions AverageLuma (and the other Average*), LumaDifference (and the other *Difference*,
  *DifferenceFromPrevious, *DifferenceToNext) and PlaneMinMaxStats returned 32 bit float, so the result
  did not compare equal to the same value written as a (64 bit double) script constant:
  e.g. AverageLuma() == 2.6 was false and AverageLuma() < 2.6 was true for an average of exactly 2.6.
  Now these computed results are 64 bit double. The min and max of a 32 bit float clip (YPlaneMin, YPlaneMax,
  PlaneMinMaxStats) are real pixel values and stay 32 bit float. Existed since 3.7.4.
- Spline: calculation and result in 64 bit double (were 32 bit float), e.g. Spline(0.1, 0, 0, 1, 1, false)
  equals 0.1, and integer x values above 2^24 are not rounded any more.
- Script: floating point constants in scientific notation: digits with an optional decimal point, then
  e or E, an optional + or - sign and the exponent digits, e.g. 1.5e-5, 2E+3, .5e1, 1e308.
  A number with an exponent is always floating point (2e3 is 2000.0, 64 bit double).
  Expr already accepted this form, so e.g. a constant can be written the same way in both.
- Format: floating point values are inserted with the shortest representation which reads back to exactly
  the same value, like Python's repr() (VapourSynth scripts build Expr strings the same way with f-strings).
  Was: 6 fixed decimals ("%lf"), so Format("{}", 1.0/65535) gave "0.000015" (2 significant digits) and
  Format("{}", 0.0000001) gave "0.000000". This made the usual use case, building an expression with Format,
  e.g. Expr(Format("x {a} *")) or Eval(Format(...)), silently inaccurate or plain wrong, without any error:
  a coefficient of 1.0/65535 became 0.000015 (1.7% off), and any value below 5e-7 became 0.
  Rules: positional notation between 0.0001 and 1e16, otherwise scientific ("1e-07", "1.5e+16"); a whole
  value keeps ".0" (read back as float); '.' decimal separator regardless of locale; a 32 bit float gets its
  own shortest digits (Floatf(0.1) -> "0.1"); nan, inf, -inf.
  Examples: 1.5 -> "1.5" (was "1.500000"), 1.0 -> "1.0", 1.0/3 -> "0.3333333333333333",
  1.0/65535 -> "1.5259021896696422e-05", Pow(2.0,70) -> "1.1805916207174113e+21".
  Note: scripts using Format("{}", x) for display now get more (or fewer) digits; use String(x, "%.2f")
  for a fixed number of decimals. String() is unchanged. GetFilterProps() JSON uses the same output.
- String(x, format): the value is passed to the format according to its conversion letter, not according
  to the value type. Was: always passed as float (the documented format is %[flags][width][.precision]f),
  so an integer conversion printed garbage: String(5, "%d") = "0", String(255, "%x") = "0",
  String(2.7, "%d") = "-1717986918"; %s, %n and %Lf crashed; "%f %f" printed stack garbage.
  Now:
  - floating point conversions f F e E g G a A: as before, integer values are converted to float.
  - integer conversions d i u o x X: integer values directly, 64 bit longs with all digits
    (String(9007199254740993, "%d") = "9007199254740993"); a 32 bit int stays 32 bit
    (String(-1, "%x") = "ffffffff", like Hex). Floating point values are truncated like Int(),
    out of the 64 bit range is an error.
  - C type size prefixes before the conversion letter (h, l, ll, L, I64..., e.g. the l in %lf or %lld)
    are accepted and ignored: the value's own type decides (32 or 64 bit integer; floating point always
    with double precision). So "%lf" works as before, and "%d" or "%x" prints a 64 bit long exactly,
    without the compiler and OS dependent "%lld" or "%I64d": the same format string works everywhere.
  - exactly one conversion; "%%" prints "%"; a format without conversion prints its text.
    Anything else (%s %c %p %n, '*' width/precision, a second conversion, a lone '%') is a script error.
  All 119 distinct format strings found in a large script collection (UniversalPluginsFolders) work as before.
- Format: optional format specification for numbers after a colon in the replacement field, like in Python
  and C#: {:.2f}, {0:x}, {name:05d}, {my_variable:.8f}. The specification is a single printf-like numeric
  conversion, the leading % is optional: [%][flags][width][.precision] and one of d i u o x X f F e E g G a A.
  Handled exactly like the format string of String(x, format): converted according to the conversion
  letter (Format("{:.0f}", 123) = "123", Format("{:d}", 2.7) = "2"), 64 bit integers exact, no C type
  size prefixes needed. Allowed only for numbers, and no other text may be in it (error otherwise).
  {a:} (empty specification) is the same as {a}. Text outside {} is not printf: Format("{:d}%", 5) = "5%".
  Examples: Format("{:.2f}", Pi()) = "3.14", Format("{:05d}|{:x}|{:#06X}", 42, 255, 255) = "00042|ff|0X00FF".
  So display text no longer needs a separate String(x, "%.2f") call.
- New script function Hex64(int [, int width]): 64 bit pair of Hex, like HexValue64 for HexValue.
  Hex is 32 bit (a negative value gives 8 digits, a 64 bit value is cut to 32 bits: Hex(4294967297) = "1"),
  so 64 bit values had no hex string conversion. Hex64(-1) = "FFFFFFFFFFFFFFFF", Hex64(4294967297) = "100000001",
  Hex64(255, 4) = "00FF". Width is 0 to 16. HexValue64(Hex64(x)) == x for any integer.
  The Hex documentation said width 0 to 16 and "16 digits for 64 bit numbers"; corrected: 32 bit, width 0 to 8.
- propShow: floating point property values in the same shortest exact form as Format: 0.1, 0.3333333333333333,
  1e-07, [1.5, 2.0, 1e+20] instead of 0.100000, 0.333333, 0.000000, [1.500000, 2.000000, 100000000000000000000.000000].
  Locale independent ('.' decimal separator).
- Fix: script floating point constants with many digits were parsed inexactly (up to a few units in the
  last place), e.g. 3.14159265358979324 gave 3.1415926535897927 instead of 3.1415926535897931 (Pi),
  0.49999999999999994 gave 0.5. Now they are parsed correctly rounded. Existed since classic Avisynth.
- Fix: Format with a large floating point value overflowed an internal stack buffer: all integer digits are
  printed ("%lf"), e.g. Format("{}", 1e60) gives 67 characters into a 50 byte buffer, Format("{}", 1e308)
  crashed. Existed since 3.6.0 (Format was added; the buffer was 30 bytes then).
- Fix: String (without format string) with a large floating point value overflowed an internal stack buffer,
  the same way as Format: e.g. String(1e60) gives 67 characters into a 50 byte buffer, String(1e308) crashed.
  Existed since classic Avisynth (30 byte buffer; String(3e38) was already 46 characters with 32 bit float).
- Fix: for loop with a limit near the end of the 64 bit range never ended (host freeze), e.g.
  for (i = 9223372036854775805, 9223372036854775807, 5) { ... } or any step going over INT64_MAX
  (or below INT64_MIN for negative steps): the loop variable overflowed and wrapped around to a value
  within the limit again. Now the loop ends when the next value would overflow. Existed since for was added
  (before 3.7.4 with a limit near 2147483647, when the loop variable was 32 bit).
- Fix: text rendering with bitmap fonts (Text, Info, propShow...) on invalid UTF-8 text (e.g. ANSI text with
  utf8=true): an incomplete multi-byte sequence at the end of the text was read past the end of the string,
  and a lead byte followed by ASCII swallowed the next characters (byte 0xE9 then "xy" showed one box, "xy" was lost).
  Now each invalid byte or incomplete sequence is one empty character and the text goes on. Existed since 3.7.4.
- Fix: external BDF fonts (font="path/to/font.bdf"): characters above U+FFFF (e.g. emoji, unifont upper
  planes, 4 byte UTF-8 sequences) were not displayed: the codepoint was stored as 16 bit, so U+1F600 became
  U+F600 and its glyph appeared for that (private use) character instead, possibly replacing a real one.
  Now codepoints are 32 bit. Glyphs with ENCODING -1 (unencoded, by BDF spec) are ignored; before they
  were all mapped to U+FFFF. Built-in fonts (Terminus, info_h) are not affected. Existed since 3.5.1.
- Internal code correctness (no change in behavior): 64 bit integer +, -, *, unary minus and Abs wrap
  around on overflow in a defined way (two's complement, computed as unsigned), instead of relying on
  signed overflow, which is undefined behavior in C++ (the compiler may assume it never happens).
  The results are the same as before, e.g. 9223372036854775807 + 1 = -9223372036854775808,
  Abs(-9223372036854775808) = -9223372036854775808.
- Internal code correctness (no change in behavior): the bit shift functions (BitLShift, BitRShiftL, BitRShiftA,
  BitShl64, BitShr64, BitSar64 and their synonyms) and the bit index functions (BitSet, BitClr, BitChg, BitTst
  and their 64 bit versions) take the shift count / bit index modulo the bit width: 0..31 for 32 bit, 0..63
  for 64 bit, the same as the rotate functions already did. A count >= the bit width or negative was undefined
  behavior in C++ (x86 masks the count at runtime, so the results were the same; a compiler could have folded
  it differently), and so was a signed left shift into the sign bit (BitLShift(1, 31), BitSet(0, 31)); these
  are done unsigned now. E.g. BitLShift(1, 32) = 1, BitLShift(1, 33) = 2, BitLShift(1, -1) = -2147483648,
  BitSet64(0, 64) = 1. All 46 tested cases give the same result as before. Documented in the bit functions page.
- Bitmap font cache: the built-in (Terminus, info_h) and external BDF bitmap fonts are created once per
  ScriptEnvironment and shared by all filters, instead of a separate copy (about 150 KB: bitmap, character
  lookup table) for each filter instance, and a new one on every frame for propShow, ApplyMessage (e.g.
  ConditionalFilter show=true, error messages, C plugins' avs_apply_message), Histogram("audiolevels")
  labels and Text inside ScriptClip. A BDF file was even read and parsed again each time.
  Measured (640x360, per frame): propShow 166 -> 52 us, ScriptClip("Text(String(current_frame))") 154 -> 37 us
  (with Prefetch(4): 42 -> 18 us), Histogram("audiolevels") 231 -> 73 us, Text with a BDF font in ScriptClip
  244 -> 35 us. The cache is freed with the ScriptEnvironment. A BDF file is read once per environment:
  a change of the file is seen after reloading the script (a new environment). Rendering is unchanged.
- Script parser, internal code correctness (no change in behavior, except the error message):
  identifiers, numbers and the variable name checks (VarExist, function names) use ASCII-only tests,
  the same as Expr and the frame property key check, instead of the C runtime isdigit/isalpha/isalnum.
  Those are undefined for negative char values, i.e. bytes >= 0x80 (a byte of an UTF-8 sequence, or an
  ANSI code page national character like á, ő, ü), assert in debug builds and depend on the locale.
  A non-ASCII character outside strings and comments now gives
  "unexpected non-ASCII character (byte 0xC3), allowed only in strings and comments".
- Internal code correctness (no change in behavior): the same ASCII-only helpers instead of
  isspace/isdigit/tolower/toupper for other text parameters and files: pixel type names (BlankClip pixel_type,
  BuildPixelType), CombinePlanes plane strings, Expr scale_inputs, ShowSMPTE offset, AviSource fourCC,
  ConditionalReader file whitespace, SetMaxCPU feature names, SetFilterMTMode filter names, Text font names
  and the case-insensitive variable name hash.
- Fix: Floor, Ceil, Round, Int, IntI, Long: values out of the 64 bit integer range, NaN and infinity
  returned garbage (e.g. Int(Pow(10.0, 30)) = -9223372036854775808); now they are a script error.
  IntI of a floating-point value outside the 32 bit range wraps around like for integers
  (IntI(4294967297.0) = 1, was -2147483648). Existed since classic Avisynth.
- Fix: Round was inexact: values just below 0.5 rounded up (0.5 - 2^-54 gave 1), odd values above 2^52
  were rounded one up. Halves are still rounded away from zero. Floor, Ceil and Round return an integer
  argument unchanged; it lost precision above 2^53 (through double).
  Existed since classic Avisynth (the integer argument case since 3.7.4).
- Fix: script integer division and modulo of the smallest 64 bit integer by -1 (e.g.
  (-9223372036854775807 - 1) / -1) froze or crashed the host process (CPU divide exception).
  Now "/" throws an "integer overflow in division" script error, "%" returns 0.
  Existed since classic Avisynth (before 3.7.4 with the smallest 32 bit integer, -2147483648).
- Fix: PlaneMinMaxStats on 32 bit float clips with threshold 0: the thresholded minimum and maximum
  (elements 2 and 3) were wrong, e.g. 0.0000001 instead of 0.0078 (luma), -0.5 instead of 0 (chroma).
  Now they equal the minimum and maximum, like for integer clips. Existed since 3.7.3.
- Fix: ConditionalReader "Type float" stored and returned 32 bit float values, so e.g. a value 0.7 read
  from the file was not equal to the script constant 0.7 (64 bit double). Now the values are 64 bit double.
  Existed since 3.7.4.
- Fix: Frac returned 32 bit float for any (also 64 bit double) argument; now the result is 64 bit double,
  32 bit float only for a 32 bit float argument (like Min, Max). Existed since 3.7.4.
  Values beyond the 64 bit integer range returned garbage instead of 0 (existed since classic Avisynth).
- Fix: script comparison operators (==, !=, <, >, <=, >=) of a 32 bit float and a 64 bit double compared in
  double, so a 32 bit float value was not equal to the same value written as a script constant:
  e.g. Floatf(2.6) == 2.6 was false and Floatf(2.6) < 2.6 was true; for values rounded up in float,
  Floatf(0.1) > 0.1 was true. Now when either side is a 32 bit float (e.g. a plugin returning
  a 32 bit float), both are compared in 32 bit float precision, like before 3.7.4 and like
  ConditionalFilter. Existed since 3.7.4.
- Fix: ConditionalFilter compared integers truncated to 32 bit (e.g. 4294967297 == 1 was true) and
  floats rounded to 32 bit float (e.g. 16777217.0 == 16777216.0 was true). Now integers are compared
  in 64 bit and floats in double precision; when either side is a 32 bit float, both sides are
  rounded to float as before. ConditionalSelect: a 64 bit index out of the 32 bit range selected a
  wrong clip instead of the default one. Existed since 3.7.4.
- Fix: propGetAll: string array properties returned only their first element; now the value is
  an array, like for integer, float and clip arrays. Existed since 3.6.0.
- Fix: propGetAsArray on a frame type property (set by plugins) returned an array of true values
  (PVideoFrame was implicitly converted to bool); now it throws an error, like propGetAny. Existed since 3.6.0.
- Fix: propGetXXX (C++ and C API) with a NULL error parameter terminated the process on a failed read
  (missing key, wrong type, index): the AvisynthError was thrown inside a noexcept function.
  Now it throws AvisynthError (C API: returns 0/NULL, the reason is in avs_get_error).
  propGetClip and propGetFrame behave the same way. VapourSynth API4 dies with a fatal error here.
  Existed since 3.6.0.
- Fix: C API avs_prop_get_clip crashed on the first use of the returned clip (returned a raw clip
  pointer instead of an AVS_Clip). Existed since 3.6.0.
- Fix: propGetClip, propGetFrame (C++ and C API) did not report errors (missing key, wrong type, index),
  *error was always 0. Script propGetClip now reports these errors like the other propGetXXX functions,
  instead of returning an empty clip value. Regression since 3.7.4.
- Hardening: C API avs_set_to_array (C++ AVSValue(const AVSValue*, int)): a NULL source with nonzero
  (or negative) size gives an empty array, array_size matches the allocation.
- Interface v14 (AVISYNTH_INTERFACE_VERSION = 14): C API additions; C++: AVSValue::AsFunction exported.
  - C++: AVSValue::AsFunction (was internal): get the PFunction of a function value, call it with
    Invoke3/Invoke3Try. New AVS_Linkage entry, returns an empty PFunction on older runtimes.
  - Function values ('n' type, e.g. a script function passed to a plugin parameter of type "n"):
    avs_val_is_function, avs_invoke3, avs_invoke3_try (like C++ Invoke3, Invoke3Try).
    The AVS_Value itself is the function handle: copy it with avs_copy_value, free it with avs_release_value.
  - avs_val_get_type: returns the type of an AVS_Value as AVS_VALUE_TYPE_xxx (like C++ AVSValue::GetType).
  - avs_invoke_try, avs_invoke2, avs_invoke2_try (like C++ InvokeTry, Invoke2, Invoke2Try):
    no-throw invoke, invoke with implicit 'last' (pass avs_void if none).
  - The _try variants return 1 on success, with the result in *result (release it with avs_release_value).
    They return 0 if the function cannot be called with the given arguments (avs_get_error returns NULL),
    or on other errors (avs_get_error tells the reason).
  - avs_create_map, avs_free_map: standalone property map, not attached to a frame (like C++ createMap, freeMap).
    Use it with the avs_prop_xxx functions; free every created map with avs_free_map.
  - avs_apply_message: write a UTF-8 text message onto a writable frame, e.g. an error (like C++ ApplyMessageEx with utf8=true).
  - AVS_CS_RGBP8, AVS_CS_RGBAP8 aliases (like C++ CS_RGBP8, CS_RGBAP8).
  - AVS_VALUE_TYPE_xxx constants (like C++ AvsValueType), plus the C-only AVS_VALUE_TYPE_ERROR.
  Example:
    // script: ApplyInt(function(x) { return x + 1 }, 5)  # 6
    static AVS_Value AVSC_CC apply_int(AVS_ScriptEnvironment* env, AVS_Value args, void* user_data)
    {
      AVS_Value i = avs_get_array_elt(args, 1);
      AVS_Value fargs;
      avs_set_to_array(&fargs, &i, 1);
      AVS_Value res = avs_invoke3(env, avs_void, avs_get_array_elt(args, 0), fargs, NULL);
      avs_release_value(fargs);
      return res; // result or error value, goes back to the script
    }
    // in avisynth_c_plugin_init2:
    avs_add_function(env, "ApplyInt", "ni", apply_int, NULL);
- Fix: avisynth_c.h dynamic loader (#define AVSC_NO_DECLSPEC, avs_load_library, Windows):
  - the 8 deprecated entries avs_is_yuv444p16, avs_is_yuv422p16, avs_is_yuv420p16, avs_is_y16,
    avs_is_yuv444ps, avs_is_yuv422ps, avs_is_yuv420ps, avs_is_y32 were in the AVS_Library struct but never
    loaded; since the struct was malloc'ed, they contained garbage: calling one crashed. Now loaded
    (optional, NULL when missing). The struct is zero filled (calloc), so a not loaded entry is NULL.
  - a failed load (e.g. a required function missing) freed the struct but not the loaded DLL (FreeLibrary).
  - the loader part did not compile without including <windows.h> and <stdlib.h> before avisynth_c.h
    (HMODULE, LoadLibraryA, GetProcAddress, malloc); it includes them now itself.
  Existed since r2487 (2016).
- C++ API: CS_xxx_CHROMA_PLACEMENT (AvsChromaPlacement) marked deprecated: never implemented,
  use the _ChromaLocation frame property.
- Interface v13.1 (AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION = 1): user defined cache hints passed upstream
  by the core, for communication between plugins (#521).
  New CachePolicyHint range CACHE_USER_FORWARD_BEGIN (0x40000000) .. CACHE_USER_FORWARD_END (0x7FFFFFFF,
  inclusive); C API: AVS_CACHE_USER_FORWARD_BEGIN .. AVS_CACHE_USER_FORWARD_END.
  Hints in this range pass through the invisible wrappers the core puts around a filter (cache, MT guard,
  Prefetch, OnCPU/OnCUDA); the filter's result is returned to the caller. Other hints, including
  the CACHE_USER_CONSTANTS (1000+) range, are not forwarded. The meaning of a key and of frame_range is up to
  the cooperating plugins.
  - Still "next filter only": other filters in between (e.g. Trim, any GenericVideoFilter not handling
    the key) return 0 and cut it. A cooperating filter may pass the key on to its own child.
  - MT_SERIALIZED: the hint is passed under the same lock as GetFrame.
  - MT_MULTI_INSTANCE: passed to every existing instance, each under its own lock; the result is the
    first instance's. Instances created later by Prefetch do not receive earlier hints (e.g. sent from a
    constructor). If an instance throws, the instances before it already got the hint.
  - Parameter and result are 32-bit int; return 0 for unknown keys.
  - Detection: interface version 13 and GetEnvProperty(AEP_INTERFACE_BUGFIX) >= 1, or interface > 13.
  Example:
    // shared header of the cooperating plugins; the key must be inside the range
    const int MYPLUGIN_HINT_QUERY = CACHE_USER_FORWARD_BEGIN + 0x1234;

    // upstream filter
    int __stdcall SetCacheHints(int cachehints, int frame_range) override {
      if (cachehints == CACHE_GET_MTMODE) return MT_NICE_FILTER;
      if (cachehints == MYPLUGIN_HINT_QUERY) return my_answer(frame_range);
      return 0;
    }

    // downstream filter, e.g. in its constructor
    int answer = (child->GetVersion() >= 5) ? child->SetCacheHints(MYPLUGIN_HINT_QUERY, param) : 0;
- Expr: relative pixel load border modes, as an optional suffix after x[dx,dy]:
  :c - clamp, the edge pixel is cloned (default, same as no suffix)      a a a | a b c d
  :m - mirror, edge pixel repeated (akarin.Expr compatible)              c b a | a b c d
  :r - mirror, edge pixel not repeated (OpenCV BORDER_REFLECT_101)       d c b | a b c d
  :k - constant filler (OpenCV BORDER_CONSTANT)                          k k k | a b c d
  :w - wrap around (OpenCV BORDER_WRAP)                                  f g h | a b c d
  e.g. "x[-2,0]:m x[2,0]:m + 2 /". Other suffixes are an error.
  :k takes the filler from the stack before the pixel reference: "k x[dx,dy]:k". It must be a
  constant (checked after constant folding): a number or a constant expression, e.g.
  "range_half x[0,-1]:k", "64 2 * x[1,0]:k". It is in the value domain of the expression: a raw
  pixel value by default, the converted value when scale_inputs is used.
  Mirror and wrap modes reflect or wrap as many times as needed (periodic), relevant on subsampled chroma planes
  where dx/dy (limited by the luma size) can exceed the plane size.
  The SSE2/AVX2 JIT reflects or wraps once, a plane where a mirror or wrap mode offset needs
  more runs in C (the other planes stay JIT); so does a plane where dx > planewidth-3 (:m, :w)
  or dx > planewidth-4 (:r). Clamp (:c) and constant (:k) are always JIT.
- Expr: relative pixel load (e.g. x[-1,0]) has an AVX2 JIT version. Before, an expression with
  relative pixels ran on the SSE2 JIT even on AVX2 CPUs; now it runs ~2x faster on them
  (1080p, 8/16/32 bit). The row edge handling is shared with the SSE2 path.
- Expr: relative pixel load (e.g. x[-1,0]) in the SSE2 JIT no longer requires SSSE3; CPUs without
  SSSE3 used to run the whole expression in C. Hugely refactored ans simplified edge handling.
- Fix: Expr: wrong results or crash (mostly x86) in the SSE2/AVX2 JIT under certain conditions: relative
  pixel loads x[dx,dy] near the row edges while many values are held on the stack (high register
  pressure). A bug in the JIT code generator's register handling, existed in earlier versions as well.
- Fix: Expr: a ternary with a constant condition (e.g. "0 a b ?") and a variable store (A@, A^), dup
  or swap among its operands: the optimizer removed the wrong part, giving a wrong result or a crash.
  E.g. "0 7 sx A^ A ?" returned 0 instead of sx; "0 sx dup ?" crashed. Such ternaries are no longer
  folded. Existed since the first Expr version.
- Fix: Expr: % (modulo) in the SSE2/AVX2 JIT now gives the same result as the C path (fmodf).
  The JIT computed x - trunc(x/d)*d in float: near multiples of d the rounded division gave a quotient
  one too big, so the result was 0 or slightly negative instead of almost d (e.g. 73 % 7.3 gave 0,
  fmodf gives 7.2999983), and the result had a small rounding error elsewhere. Integer operands below
  2^24 and power-of-two divisors were not affected.
  Now the remainder is computed exactly (SSE2: in double, AVX2: by FMA) and corrected when the
  quotient was one too big; the result has the sign of x (also -0), d == 0 gives NaN, like fmodf.
  Exact while |x/d| < 2^24.
  Bug existed since % was added (r2574).
- Fix: Expr: tan in the SSE2/AVX2 JIT was inaccurate: up to ~8% relative error (e.g. tan(0.5) gave
  0.528 instead of 0.546), and ~3-4% near +/-pi/2. New implementation: range reduction to [-pi/4, pi/4],
  minimax polynomial, -1/tan(r) in odd quadrants. Max difference from the C path (std::tan) is ~3.5 ulp
  (relative error ~2.5e-7). On the SSE2 path (CPUs without AVX2) the precision of sin, cos and tan
  decreases for |x| above about 50000.
  Bug existed since tan got JIT support in 3.7.4.
- Fix: Expr: crash or wrong output when round, floor, ceil or trunc came before a relative pixel
  load (e.g. x[1,0]) or asin/acos/atan. The SIMD path selection (narrowing down) loop stopped at the
  first rounding op, so later ops were not checked. A relative pixel load then ran on the AVX2 JIT,
  which does not implement it (crash on AVX2 CPUs). Functions asin/acos/atan ran on the SSE2/AVX2
  JIT, which does not implement them (wrong output).
  Bug existed since round/floor/ceil/trunc were added in 3.7.1.
- Fix: TemporalSoften scenechange threshold now is calculated from the full frame width. It was rounded
  down to mod 32, a leftover from the 2002 ISSE SAD code which skipped the right-edge bytes; current
  SAD routines sum the whole row, so for non-mod32 widths scene changes were detected slightly too easily.
- Fix: TemporalSoften scenechange on frames over ~8.4 m pixels (e.g. 8K): the frame SAD and the
  threshold overflowed 32 bits, so scene changes were missed and frames were probably blended across the cut.
  Both are now 64-bit.
- Fix: RGBDifference, RGBDifferenceFromPrevious, RGBDifferenceToNext on RGB32 (SSE2): when the width
  was 2 or 3 more than a multiple of 4, only the first of the leftover pixels at the right edge of each
  row was counted. RGB64 was not affected.
- Fix: NewVideoFrame: frame buffer size was calculated as int pitch*height, which wrapped for frames over
  2 GiB (signed integer 32 max)
  A wrapped size could pass the buffer size limit check with an undersized buffer, e.g.
  BlankClip(width=16384, height=32768, pixel_type="RGB64") (4 GiB) wrapped to 0 and got a 64-byte buffer.
  Such frames now give the error "Requested buffer size of 4294967296 is too large".
- Fix: Histogram(mode="color") at 10-16 bit: the plotted brightness overflowed when one color filled a
  large area (count * 2^(bits-8) over int32, e.g. a flat 4096x2160 16-bit clip), drawing a dark dot
  instead of a white one. 8 bit was not affected.
- Fix: Blur/Sharpen 10-14 bit: the SIMD paths (SSE2, SSE4.1, AVX2) did not clamp to the bit depth
  maximum, e.g. 10-bit Sharpen(1.0) gave values up to 2035.
- Blur/Sharpen: more precise integer kernel, identical in all paths (C, SSE2, SSSE3, SSE4.1, AVX2).
  The SIMD paths used 7 bit weights (8 bit: max error up to 2, e.g. Blur(1.58)), the C path (RGB24/48 and
  the right edge of non-mod16/32 widths) 15 bit ones. Now all use a weight with 15 fractional bits in
  the form center + (left + right - 2*center) * w (pmulhrsw), max error 0.5. Output changes slightly for amounts
  other than +/-1.0. New SSSE3 path for 8 bit; the 8 bit SSE2 path (CPUs without SSSE3) is about 20%
  slower. MMX paths removed (x86, CPUs without SSE2).
- Fix: Blur/Sharpen accepted NaN as amount (e.g. Sharpen(0.0/0.0)), giving garbage weights and output;
  now rejected by the range check.
- Optimize: AverageLuma, AverageChromaU/V, AverageR/G/B/A: new SSE2 path for 10-16 bit
  (1.3-1.9x vs. C); 8 bit SSE2/ISSE sums are 64-bit, so frames over ~8.4 million pixels (e.g. 8K) no
  longer fall back to C (about 2.5x faster there).
- Optimize: LumaDifference, RGBDifference and the other xxDifference functions on x86 without SSE2:
  ISSE SAD is now shared with TemporalSoften (RGB32 variant added), 64-bit sum, so large frames no
  longer fall back to C. Its RGB32 path no longer counts the alpha of the last pixel
  for odd widths.
- Optimize: TemporalSoften AVX2 path for 8 and 10-16 bit: 1.1-1.3x in average mode (threshold 255),
  1.3-1.5x with thresholds (1080p, radius 1-3). (i7-11700)
- TemporalSoften 10-16 bit: the average is rounded half up in all paths (C, SSE2, SSE4.1, AVX2), they
  give identical results and no longer depend on the CPU rounding mode (MXCSR). Was round to nearest
  even; the result differs (by 1) only on exact 0.5 averages, which occur only when scenechange left an
  even number of frames.
- Fix #524: Overlay crashed (access violation) with use444=false when the base and overlay clips were
  4:1:1, 4:4:0 or 4:1:0 and differed only in having an alpha plane (e.g. YUVA440P8 base, YUV440P8
  overlay, or the other way round). The overlay frame was not fetched for these working formats.
  Test version regression (YUVA 4:1:1, 4:4:0 and 4:1:0 formats are new in 3.7.6).
- Fix: "Text" (and "Subtitle" gdi=false) on 4:4:4 formats with a fading halo (halo_color=$FFxxxxxx,
  shaded background box): the U and V planes of the background were faded toward 16 (the luma black
  level) instead of the chroma center, shifting the box's hue. Now it fades like the subsampled
  formats do (7/8 toward 128, or 0.0 for float). Regression since 3.7.3 (text rendering rewrite).
- Fix: CombinePlanes: _ChromaLocation now follows the clips the target U and V planes come from
  (it was always copied from the first clip, e.g. also when luma came from a Y clip and chroma from
  another one). U/V from the U/V planes of differently sited clips: removed. U/V from greyscale clips
  (e.g. ExtractU/ExtractV output): the first clip's is kept. Targets without subsampled chroma
  (Y, YA, 4:4:4, RGB): removed.
- Fix: CombinePlanes with a single clip and a target of different chroma subsampling (e.g. YV12 to
  YV24, planes="Y"): the zero-copy path returned a malformed frame (chroma planes of the source size).
  Existed since r2487 (2017).
- CombinePlanes YA support finished: greyscale clips with planes="YA" (no pixel_type) give a YA clip;
  the default source planes for a YA target are "YA".
- YA support in UToY8/VToY8, UToY/VToY, ExtractU/ExtractV, PlaneToY("U"/"V") and YToUV:
  U/V extraction from a YA clip reports that it has no such plane; YToUV accepts YA clips
  (their Y plane is used, as for Y clips: YUV 4:4:4 output when no Y clip is given).
- CombinePlanes: target planes not listed in "planes" keep the first clip's plane at the same
  position (Y/G, U/B, V/R, A), or, when the first clip has no such plane, are filled with a neutral
  value (U/V chroma center, alpha opaque, Y/R/G/B black: 0 or 16 depending on the _ColorRange of
  the first clip's frame).
  They were undefined before (e.g. a transparent alpha), unless the first clip's frame could be
  reused in place.
- Chroma placement unified: ConvertToXXXX, resizers, Overlay, Layer, Subtitle and Text use the same
  placement names and default (explicit -> _ChromaLocation -> format default) and the same per-axis
  siting, valid for every subsampled format (e.g. 4:4:0 "left" = "center").
  - ConvertToYUV4xx: siting offsets are calculated per axis instead of per-format tables; every placement
    is accepted for every subsampled format (4:2:2/4:1:1 "top"/"bottom"/"dv" no longer throw).
    4:1:0 "left"/"top" are sited as named (were treated as "top_left").
  - Resizers: same siting calculation. Fixed "dv" (both planes were sited on the top row, U belongs to
    the bottom one) and the ignored 4:1:0 vertical siting.
  - Fix #525, Overlay: "placement" is the base clip's siting. The overlay clip and a color mask keep
    their own (_ChromaLocation; else the base's when of the same subsampling, else the format default)
    and are re-sited when it differs, also when the format already matches, also with use444=true.
    Sitings are exact (no 3-value reduction); only the mask kernel is approximated (see Overlay docs).
  - Layer: the "placement" default is the base clip's _ChromaLocation (was: always "mpeg2").
  - Overlay, Layer, Subtitle, Text: a placement without its own mask/text kernel uses the nearest one
    instead of "left" (e.g. "top"/"bottom" -> centered on 4:2:x/4:1:1; 4:4:0 "left" -> box average).
  - Text, Subtitle (gdi=false): filtered "top_left" kernel (1-2-1 around the top-left luma sample:
    3x3 on 4:2:0, vertical on 4:4:0). Was rendered as "left", on 4:2:0 half a luma row off.
  - Subtitle (gdi=true) on YUY2: placement-aware, identical to YV16 (was: always centered chroma).
- Fix #525: VfW: high bit depth YUVA 4:4:0 is exported as 8-bit 'I440' (Y, U, V plane order), but its
  8-bit conversion keeps the alpha plane and was written in V, U order, swapping the chroma planes.
  The plane order check now applies to any 4:4:0 format.

20260928 3.7.5.r4726 (pre 3.7.6)
--------------------------------
- Fix #519: C API filters running as ``MT_NICE_FILTER``: concurrent calls on the same filter instance
  shared the wrapper's error fields. Thus there was a possibility that errors could be lost or reported
  for the wrong frame, or vice versa, raised for a frame that was otherwise O.K. 
  Now each call gets its own copy of the filter info.
- Fix #495 (debug builds only): VideoFrame::CheckMemory() ignored the allocation margin and
  reported a buffer overrun for every frame.
- Fix #495 POSIX debug builds failed to compile (now forwards the error to stderr).
- Fix #523: C++ API (AVS_Linkage), interface V13 regression (r4721 test build):
  - new V13 VideoInfo entries were added but without shrinking the reserved area (GetNeoEnv moved by 4 pointers)
  - Plugins built with the V13 header called the new VideoInfo functions through null entries 
    when used against older runtimes. Now the linkage call macros also check the entry for null

20260928 3.7.5.r4721 (pre 3.7.6)
--------------------------------
- ConvertBits: source range (_ColorRange) is now detected per frame when "fulls" is not given, instead
  of being fixed once from frame 0 at filter creation. Fixes #516: the frame#0 request during filter
  creation could hide an error message/exception raised by an upstream filter.
  - Use case: e.g. spliced clips with different _ColorRange flags; ConvertBits no longer calls GetFrame(0)
    during script evaluation.
  - "fulld" omitted: mirrors each frame's source range; "fulld" given: output range is pinned.
  - "fulls" given explicitly: classic fixed-range behavior.
  - Same bit depth with "fulls"/"fulld" omitted (e.g. ConvertBits(16) on a 16-bit clip) still returns
    the clip unchanged.
  - Internal ConvertBits calls (ConvertToRGB/YUV "bits", VfW export bit-depth mapping) benefit as well.
  - Fix (could be reached only from this new per-frame mode): same-bit-depth limited->limited integer
    conversion (C/SSE4.1/AVX2) computed an invalid shift and misread 8-bit data; 32-bit float
    same-range conversion added rounding noise. Both are now plain pixel copies.
- New formats: YUV(A) 4:4:0 and 4:1:0 (8-32 bits), 4:1:1 over 8 bits, Y+alpha (YA, 8-32 bits).
  - ConvertToYUV(A)440, ConvertToYUV(A)410, ConvertToYUV(A)411 (all bit depths), ConvertToYA.
  - Internal filters support the new formats (Is411() replaces the 8-bit-only IsYV411() checks);
    Layer, Overlay, Text/Subtitle: 4:1:0 and 4:4:0 support; Text/Subtitle: 4:1:1 "left" placement.
  - Overlay: YA support; YUVA/YA "output" keeps (or adds) alpha instead of dropping it.
  - ColorBars: 4:1:0 and 4:4:0 support. ImageReader: 8-bit YUV440 and YUV410.
  - AviSource: YVU9, I410, I411, I440 input (410/440 new, alternative 411 FourCC).
  - VfW export: YUV410 as YVU9, YUV440 as I440; 8-bit YA as Y2[0][8] (interleaved Y,A like ffmpeg's YA8);
    high bit depth 411/410/440 silently down-converted to 8 bits.
  - BuildPixelType: 440/410/YA support.
  - Added "YUV410"/"YUVA410" to the allowed 8-bit format strings, and FFmpeg-style alternate names for
    32-bit float formats (e.g. YUV420PF32, RGBPF32, YF32, YAF32).
- Fix #518: "Mask" on RGB32 clips narrower than 4 pixels: the SSE2/AVX2 code wrote 16 bytes starting
  before the row (memory corruption before the frame buffer).
- Fix #520: Possible access violation on script environment destruction when a frame held another frame
  as a frame property depending on internal frame registry ordering.
- Bump interface version to v13 (new video format constants).
- Fix: ConvertBits: ordered dither on packed RGB48/RGB64 with dither_bits 1-7 (bit-depth gap over 8)
  failed with "truerange specified for non-planar source". The packed->planar conversion used for
  dithering now happens before the automatic pre-conversion step, so the whole dither chain runs planar.
- rstdoc: add BuildPixelType page; update filter docs for YA; document ConvertBits per-frame range
  handling and its dither helper conversions; document AcquireGlobalLock/ReleaseGlobalLock better (#444).
- Fix test version regressions (3.7.6 not yet released):
  - Overlay: masked blend (greymask=false, native non-4:4:4) read the chroma mask at luma resolution
    (access violation).
  - AVX-512 horizontal resampler (16-bit output): up to the last 31 pixels of a row were left unwritten
    for certain widths (seen in 410->444 chroma upscaling).
  - Fix #514: Layer op="mul" ignored the overlay's alpha mask when not using full opacity. 
    (regression since r4589 test).
- Fix: TurnLeft/TurnRight: the mod alignment check for sources with different horizontal and vertical
  chroma subsampling (4:2:2, 4:1:1, and the new 4:4:0) tested the source dimensions instead of the
  post-turn ones (e.g. 4:2:2 needs a mod-2 source height, which becomes the width), so invalid clips
  passed and wrong error messages were shown. Pre-existing bug.

20260827 3.7.5.r4669 (pre 3.7.6)
--------------------------------
- New array syntax: add dictionary-style ArraySet (replaces or appends)
- New array syntax: add dictionary-style ArrayDel (deletes by key, no-op if not found)
- New array syntax: add ArrayIndexOf which returns the actual index of the dictionary-style array search
  See https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/script_ref/script_ref_arrays.html
- Fix #494: RGB->YUV 16-bit conversion overflow; switched to a 32-bit float workflow
  instead of 64-bit integer (for performance). Test version regression.
- Fix #496: RGB->YUV AVX2 path used the wrong test for checking full-range destination (full_d). Test version regression.
- Fix #497: YUV->YUV conversion chroma issues (in test code path prepared but not yet live).
- Fix #498: SIMD rounding correction for planar RGB8 full range -> Y10 limited range
  conversion. Test version regression.
- Fix: RGB->YUV matrix Y offset: no unity correction was applied when converting
  narrow-range RGB to full-range Y.
- Fix #499: RGBAdjust: an uninitialized conditional parameter caused the existing
  rgbadjust_ branch to always run regardless of settings. Also fixed a memory leak
  when freeing LUT tables.
- Fix: AVX512 horizontal resampler coefficient preparation for fixed type coeff advances.
  Test version regression.
- Fix: TemporalSoften 16-bit scalar (C) rounding.
- Fix: AVX2 YV24 (4:4:4) source alpha packing. Test version regression.
- Fix: Expr: a typo checked the output clip's IsYUVA() instead of the source clip's
  when selecting per-source plane enums, which could read the wrong plane for certain
  mixed colorspace expressions.
- Fix: static-analysis findings (memory leaks / buffer overruns, no
  user-visible behavior change), tagged AVSP001-AVSP018: ColorBars audio array leak,
  FastReadStream pHeaders array leak, ConvertAudio temp buffer allocation check,
  AVIReadHandler streamBuffer leak, the script parser's Spline work buffer (now
  RAII-managed), the TimeStretch plugin's buffer offset/memcpy undefined behavior,
  Levels use_lut+dither buffer overrun, the script parser's arg_names array overrun,
  and a PluginManager constructor memory leak.
- Fix #505: Expr Vector-C relative-row addressing (x[dx,dy]) ignored the current row
  entirely. Additionally the row byte offset for 16-bit/float sources were mis-scaled.
- Fix #506: Compare 32-bit SAD/SD accumulators could overflow on large frames (e.g. 4K RGB32)
  now 64-bit unconditionally, not only for 10+ bit formats.
- Fix #507: Compare RGB24/RGB48 MAD/MD denominator divided by a hardcoded 4 (assumed
  4 channels/pixel) instead of the actual component count (3).
- Fix #508: Compare uninitialized internal mask could give non-deterministic MAD/MD
  results for RGB48/RGB64.
- Fix #509: ConvertBits automatic preconversion for large dither_bits gaps (e.g.
  16-bit source with dither_bits=1) silently dropped the dithering, falling back to
  a plain bit-depth expansion.
- Fix #510: Layer "Mul" raw multiply product used a plain bit shift instead of the
  existing MagicDiv, so near-max products came out one unit too low (e.g. 255*255 -> 254).
- Fix #511: ConvertYUV444ToRGB/ConvertRGBToYUV444 left the synthesized alpha plane
  uninitialized when converting an alpha-less source to an alpha-carrying target.
- Fix #512: "Overlay" masked "add"/"subtract"/"darken"/"lighten"/"difference"/"exclusion"/
  "softlight"/"hardlight" a fully-opaque mask did not reproduce the same result as omitting the mask.
  As a side effect, also added finer opacity-granularity over 8 bits at integer formats.
- Fix: ArrayIns/ArraySet/ArrayDel: bounds check the index parameter(s) (preventing Access Violation)
- Fix/optimize: avs/minmax.h content now is force-inlined, since MSVC placed a function call for them! 
  (checked with actual disassembly).
  Plus: wrap min/max/clamp in an anonymous namespace to prevent a theoretical translation unit mismatch across archs
  (e.g. when SSE2/AVX2/AVX512 specific .cpp files are built with different per-file compiler flags). 
  Part of our public headers, but no interface change was done.

20260622 3.7.5.r4626 (pre 3.7.6)
--------------------------------
- Fix (20260518-dev) regression: Subtitle raised an error on grayscale (Y-only) clips
  (regression from recent gdi/placement refactoring).
- Make Overlay's internal 444 conversion to give bit-identical results for C and SIMD, add AVX2 remove ISSE path
- Make Overlay's "multiply" to give bit-identical results for C and SIMD

20260620 3.7.5.rXXXX (pre 3.7.6)
--------------------------------
- Fix #485: AVX2 horizontal resampler for PlanarRGB(A) to packed RGB32/RGB64
  missed processing the right-edge tail pixels in each row.

20260611 3.7.5.rXXXX (pre 3.7.6)
--------------------------------
- Resampler AVX512: cleanup — remove obsolete/duplicate kernel variants superseded
  by the pretransposed-coefficient approach introduced on 20260610.

20260610 3.7.5.rXXXX (pre 3.7.6)
--------------------------------
- Resizers: AVX512 H-resizer precomputed coefficient table (contribution: DTL2020).
  resize_prepare_coeffs_AVX512_H builds a transposed/unpacked coefficient table
  (pixel_coefficient_AVX512_H) before the row loop, so permute indices and
  coefficients are no longer re-derived per-row inside the kernel.
- Resizers: new AVX512 H-resizer "_pretransposed_coeffs" kernels for uint8
  (mpz_ks4/ks8/ks16, mpz_2s32_ks64, 2s32_ks8) and uint16
  (mp_ks8, 2s32_ks4/ks8, 4s16_ks8, 4s16_ks48); each templated on UseVNNI so
  one implementation covers both VNNI/VBMI ("fast") and BASE AVX512 paths.
  2s32_ks8 uint8 kernel reworked into this common VNNI/BASE-friendly form.
  New kernels wired into the AVX512 H-resizer dispatcher.
- Resizers: fix permutex2var_epi8 simulation — rework and correct castsi
  zero-extension usage; fix coefficient table layout in resize_prepare_coeffs_AVX512_H.
- Resizers: AVX512/AVX2 float H-resizer dispatch updated for the pretransposed-coeff
  path; dispatching logic and comments revised.

20260529 3.7.5.rXXXX (pre 3.7.6)
--------------------------------
- Fix #482: YV411 (4:1:1) to higher-bit-depth YUV conversion: perform chroma
  subsampling first, then bit-depth conversion, instead of the reverse order that
  produced incorrect output for all non-8-bit targets.
- Layer: fix regression in PlanarRGB(A) "add" mode — opacity was inadvertently
  ignored after the recent packed/planar RGB refactoring.

20260518 3.7.5.r4604 (pre 3.7.6)
--------------------------------
- Fix: 32-bit MSVC build — __popcnt64 is unavailable in 32-bit targets; use the
  32-bit-compatible equivalent instead.
- Subtitle: add "placement" string parameter — chroma location hint for subsampled
  YUV (4:2:0, 4:2:2, 4:1:1). When gdi=true, all three siting modes are supported:
  "MPEG2"/"left" (default), "MPEG1"/"center", and "top_left" (UHD 4:2:0/4:2:2).
  Default is read from the _ChromaLocation frame property, falling back to "left".
  When gdi=false only "left" and "center" are implemented (same as Text).
- Subtitle: add "gdi" bool parameter. When false, Subtitle uses the built-in bitmap
  font (Terminus) instead of Windows GDI rendering (same path as Text). Faster and
  cross-platform compatible; placement is then limited to "left"/"center".
  Default: true.
- Text: add "gdi" bool parameter (accepted, has no effect; API compatibility with
  Subtitle — on non-Windows Subtitle is aliased to Text). Default: false.
- Subtitle Antialiaser (Windows GDI): GetAlphaRect() now has SSE4.1, AVX2, and
  AVX512 SIMD implementations.
  Internal mask buffer refactored to row-interleaved SoA layout for correct
  chroma-placement-aware UV compositing via prepare_effective_mask_for_row
  downsampling (8 MaskModes covering all subsampling ratios x siting variants;
  SIMD rowprep dispatch matching Overlay/Layer).

20260508 3.7.5.r45xx (pre 3.7.6)
--------------------------------
- ShowCRC32: new "channels" (select planes), "mode" (0=combined, 1=per-plane), and
  "showmode" (0=display, 1=display+frameprop, 2=frameprop only) parameters;
  frame property "ShowCRC32" is an int64 array of unsigned 32-bit CRC values;
  planar RGB(A) planes always in R,G,B,A order; packed formats with default parameters
  hash the raw buffer unchanged (backward-compatible).
- rstdoc: document Invert's chroma inversion behavior

20260506 3.7.5.r4589 (pre 3.7.6)
--------------------------------
TL;DR (since r4565):
- Layer/Overlay/Merge: weighted and masked-merge kernels unified into a shared family (C/SSE4.1/AVX2/NEON);
  SIMD chroma-placement mask downsampling for 4:2:0/4:2:2/4:1:1 sources;
  "placement" parameter for Overlay "blend" (new) and Layer (new "top_left" option added):
  values are "mpeg2" (default), "mpeg1", "top_left".
- Layer: new "mulovr" mode (Overlay-compatible YUV multiply with luma-driven chroma desaturation);
  new "top_left" placement option; legacy MMX/iSSE removed.
- Merge (non-masked) C/SIMD integer arithmetic unified.
- SIMD additions: AVX2/SSE4.1/NEON float chroma-mask row preparation; AVX2 float weighted merge.
- Further optimizations: Invert (AVX2/SSE2), ExtractX (direct packed-RGB path),
  ConvertBits int depth-reduce C loop, PlanarRGB(A)->RGB32/64 (AVX2).
- SetFilterProp: conditional injection by filter argument value; capture mode;
  SetFilterPropPassthrough helper; GetFilterProps() diagnostics function.
  See also: https://github.com/AviSynth/AviSynthPlus/issues/393
  and the online documentation at https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/setfilterprop.html

- Bug fixes: Text("\n") crash on zero-length lines; Layer no longer silently rounds odd x/y
  offsets on subsampled YUV — accepts them as-is like Overlay; ceiling formula for
  non-grid-aligned positions — last chroma column/row is no longer skipped in either filter.
Full change list: https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/changelist376.html

- Layer: add "mulovr" mode — Overlay-style multiply for YUV(A) formats only (RGB raises an error).
  The overlay luma (Y) plane drives darkening of all base planes: dark overlay Y pulls base luma toward
  black and simultaneously desaturates base chroma toward neutral (128d for 8-bit integer, 0.0 for float).
  Bright overlay Y (max value) leaves the base unchanged.
  Matches Overlay(mode="multiply") within ±1 LSB for all bit depths and chroma placements.
  Supports 8-16-bit integer and 32-bit float; all YUV subsampling (Y/411/420/422/444); alpha-aware
  (YUVA) and non-alpha sources; "placement" parameter for correct 4:2:0 / 4:2:2 mask downsampling.
  For greyscale (Y-only) clips, there are no chroma planes to desaturate so the luma formula is
  numerically equivalent to Layer "mul" (within ±1 LSB from integer rounding paths).
  Implemented as a two-pass function like "lighten"/"darken": pass 1 handles chroma using
  spatially-averaged overlay Y; pass 2 handles luma at full resolution.
- Overlay/Layer "blend": remove stale constraint that limited float masked-merge dispatch to MASK444 only.
  All MaskModes (MASK420/MPEG2/TOPLEFT, MASK422/MPEG2/TOPLEFT, MASK411) are now dispatched to AVX2,
  SSE4.1, NEON, or C fallback — matching the already-full integer dispatch path.
- Overlay/Layer "blend": float chroma-mask row preparation (scratch path) now dispatches to SIMD helpers
  (AVX2, SSE4.1, NEON) before falling back to C, matching the integer scratch path pattern.
- Merge/AveragePlane/MaskedMerge: add AVX2 float weighted-merge implementation; remove obsolete iSSE
  code; make memory loads unaligned so the routine is safely callable as a building block from Overlay/Layer.
- Fix of a recent regression: MSVC non-SIMD C reference float stride fix used by debug C implementation of 
  float vertical resampler.

20260425 3.7.5.rXXXX (pre 3.7.6)
--------------------------------
- Layer: remove legacy MMX/iSSE (x86-only) code paths from all YUV modes.
  Replace hand-rolled integer min/max with std::min/std::max.
- Fix: Text filter crash when input contains a zero-length line (e.g. Text("\n") with an empty
  first line). Line length was not checked before accessing line data.

20260422 3.7.5.rXXXX (pre 3.7.6)
--------------------------------
- Refactor/optimize: Unify three separate masked-merge implementations that existed independently
  in Layer, Overlay, and Merge into a single shared kernel family parameterized on MaskMode and
  pixel type (masked_merge_c, masked_merge_sse41_impl, masked_merge_avx2_impl, masked_merge_neon).
  Layer's special two-pass modes (lighten, darken, mulovr) retain their own implementations.
- Layer/Overlay/Merge: SIMD precalculation of chroma-placement-corrected mask rows for subsampled
  formats (4:2:0, 4:2:2, 4:1:1). SSE4.1, AVX2, and NEON handle all placement variants
  (MASK420/MPEG2/TOPLEFT, MASK422/MPEG2/TOPLEFT, MASK411), enabling full SIMD throughput in the
  main blend loop for non-444 sources. Previously the main loop ran C-scalar for these formats.
- Layer: add "top_left" option for the "placement" parameter — HEVC/AV1 left+top co-sited chroma
  placement (point-sample, no filtering, fastest). Affects "mul", "add", "subtract", "lighten",
  "darken", and "mulovr" modes with 4:2:0 / 4:2:2 sources.
- Overlay "blend": add "placement" parameter for correct luma-mask downsampling in 4:2:0 and 4:2:2
  clips. Values: "mpeg2" (default, triangle filter), "mpeg1" (box filter), "top_left" (point-sample).
- Accuracy: integer masked merge now uses magic-number division ("magicdiv") for exact per-element
  results at all bit depths (8-16 bit), replacing the approximation from arithmetic right-shift.
  Plain weighted (non-masked) merge uses the same 15-bit arithmetic in C as in SIMD, eliminating
  subtle C/SIMD output divergence.
- Optimize: add AVX2 path for flat-weight (non-masked) 32-bit float weighted merge.
- Layer: packed RGB "add"/"subtract" cleanup after the refactoring — fix minor inconsistencies,
  clarify comments, remove dead code paths.
- Invert: add proper AVX2 and SSE2 SIMD paths for planar luma and chroma.
  (An earlier attempt noted "no really gain"; this is the full vectorized implementation.)
- Optimize ExtractX (ExtractR/G/B/A/Y/U/V): handle packed RGB formats directly instead of routing
  through a PlanarRGB(A) conversion, avoiding an unnecessary frame copy.
- ConvertBits: restructure integer-to-integer depth-reducing C loop to be more optimizer-friendly,
  enabling auto-vectorization by the compiler.
- Optimize: PlanarRGB(A) -> RGB32/RGB64: add AVX2 conversion path.

20260401 3.7.5.rXXXX (pre 3.7.6)
--------------------------------
- CMakeLists: add option to pre-supply external DevIL library path and include directory
  (-DDEVIL_LIBRARY / -DDEVIL_INCLUDE_DIR) for environments where DevIL is not in the default
  search path.
- CMakeLists: ensure all compiler parameter settings (warnings, compile options) are applied to
  plugin sub-projects as well as the core library. Previously some flags were missing in plugins.

20260331 3.7.5.r45XX (pre 3.7.6)
--------------------------------
- SetFilterProp: new conditional form — inject a frame property only when a named call argument
  equals a given match value or any element of an alias array (e.g. all equivalent string
  representations of the same colorspace constant). String comparison is case-insensitive.
  Both positional and named call sites are matched.
  Syntax: SetFilterProp(filter, param_name, param_match_or_array, key, value [, mode])
- SetFilterProp: capture mode (undefined() value) — capture the actual call-time argument
  value and stamp it as a frame property of the same name. Works for positional and named calls.
- SetFilterPropPassthrough(filter) — compatibility shim for old filters that predate frame
  property support (e.g. ColorMatrix). Copies all input frame properties to the filter's output.
  Self-healing: becomes a no-op per frame once the plugin is updated to use NewVideoFrameP.
  Must be combined with SetFilterProp rules if specific properties should override the inherited
  values (passthrough runs first, injections run after).
- GetFilterProps() — returns all registered SetFilterProp rules as a JSON string (diagnostics).
- doc: add SetFilterProp / SetFilterPropPassthrough documentation page.
  Addresses https://github.com/AviSynth/AviSynthPlus/issues/393 and more.

20260328 3.7.5.r4565 (pre 3.7.6)
--------------------------------
- Add ColorbarsUHD
- Fix: LruCache self-tuning cache resize: raised ghost-hit threshold from ghosted>0 to ghosted>1,
  preventing unbounded cache growth during backward seeking (Issue #379) and Bob/SeparateFields
  access patterns (Issue #270).
- Fix: VideoFrame::Release() race condition in frame property cleanup under multi-threaded use
  (stability fix for static-frame sources such as ColorBars, BlankClip).
- Histogram "color"/"color2": add targets100 parameter: the 6 ColorBars target boxes at 100% luma scale.
- Fix: YUV<->RGB conversion with quality=true at 10-14 bit sources (regression).
- Fix: Histogram "color"/"color2": "target" parameter no longer acts as master switch for "axes".

20260306 3.7.5.r4554 (pre 3.7.6)
--------------------------------
- Reenable YUY2 in planar target conversions as source (disabled in r4549)
- ConvertToY also gets bits and quality parameters, latter is used when source is RGB.

20260305 3.7.5.r4549 (pre 3.7.6)
--------------------------------
- Fix: memory leak in Subframe/MakePropertyWritable after static-frame sources (ColorBars, BlankClip)
- any->YUV conversions (See https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/convert.html).
  - accept bits and quality parameters, similar to ConvertToPlanarRGB
  - the legacy 8-bit-named functions (``ConvertToYV12``, ``ConvertToYV16``, 
    ``ConvertToYV24``) allowing high-depth sources.
  - "ConvertToYUY2": rewritten to route all conversions through YV16.
  - "ConvertToYUY2": ``ChromaOutPlacement`` parameter added (was missing, present in ConvertToYV16).
  - "ConvertBackToYUY2": kept for backward compatibility; now forwards to ``ConvertToYUY2``. The pre-2.5 left-pixel-only chroma hack is no longer
    needed or applied; the YV16 lossless repack path avoids chroma resampling loss entirely for roundtrip workflows.
  - 8 bit packed RGB formats are converted to planar RGB before 444 conversion.
    Utilizing the optimized planar RGB infrastructure.
  - Fix: "ConvertToYUY2" / "ConvertToYV12": progressive YV12<->YUY2 conversion (use generic YV16/YV12 path)
  - Fix: "ConvertToYUY2": ``_ChromaLocation``, ``_Matrix`` and ``_ColorRange``
    frame properties were not read from YV12 source frames and not written to YUY2 output frames 
    in the old legacy direct conversion path.
  - Fix: "ConvertToYUY2": SSE2 interlaced upsampling used wrong weighting direction, differing from the C reference implementation.
- Update https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/convert.html
  - matrix syntax
  - ConvertToYUY2
  - ``bits`` and ``quality`` parameters
- Update Sampling https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/advancedtopics/sampling.html with historical content notes 
  on legacy ``YUY2`` handling.

20260220 3.7.5.r4529 (pre 3.7.6)
--------------------------------
- Fix Colorbars inaccurate 10+ bit, by using ground truth linear RGB, similarly to ColorBarsHD.
  - Full refactoring.
  - update doc: https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/colorbars.html
- Histogram "color" and "color2" (Vectorscope modes) 
  - full refactoring.
  - Drawing is now matrix and color range aware. target positions (75%) +-I and +Q.
  - add individual overlay options:
    added ``matrix``, ``graticule``, ``targets``, ``axes``, ``iq``, ``iq_lines``, ``circle``
    parameters
  - Fix: copy alpha from clip, initialize alpha to zero in the histogram area. 
  - Accurate pixel positioning and scaling to the active histogram area, 
    limited/full range aware.
  - update doc: https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/histogram.html


20260216 3.7.5.r4523 (pre 3.7.6)
--------------------------------
- Fix r4504 regression YUV->RGBP bit-depth changing full-scale SSE2/AVX2 bug (exchanged G,B storage)
- "Layer" YUV mul/add/subtract/lighten/darken: refactor chroma placement calculation, allowing SIMD optimization in the main frame processing
- "Layer" YUV/RGBP mul/add/subtract/lighten/darken: refactor function dispatchers, add AVX2 path (LLVM/clangcl recommended)
- Fix C-only vertical resampling code which added more rounding than needed (regression since pre-3.7.5 20250427)
- Invert: per-plane processing for planar formats, use C even in AVX2, proper chroma inversion
- New: AddAlphaPlane opacity parameter
- New: ResetMask opacity parameter
- rstdoc: document "opacity" in AddAlphaPlane and ResetMask
- rstdoc: detail Layer "use_chroma" and opacity
- Overlay "Blend": more speed, but keep accuracy, use float only where really needed
- Layer: use YV16 internally for YUY2 (lessen source code bloat)

20260213 3.7.5.r4507 (pre 3.7.6)
--------------------------------
Fix Layer "add" 8 bit, regression in r4504

20260212 3.7.5.r4504 (pre 3.7.6)
--------------------------------
* Fix: inaccurate ColorBarsHD 10+ bit values. Now they are derived from the 32-bit float 
  RGB definitions instead of upscaling a 8 bit precalculated YUV value.
  Fix ColorbarsHD Ramp right side to 100 %White
* Fix: GreyScale + SSE2 + RGB32 + matrix="RGB" overflow. 
  Rare usage; "RGB" matrix (Identity) uses a 1.0 coefficient which exceeds the signed 16-bit 
  SIMD limit of 32767 at 15-bit precision. Added bounds checking to fallback to C-code for any 
  coefficients >= 1.0 or < −1.0.
* Fix: YUV->RGB limited range matrix accuracy for 10-16 bits.
* Use a different rounding in matrix coefficient's integer approximation.
* "ConvertToPlanarRGB": ``bits`` parameter: on-the-fly bit-depth conversions to YUV->RGB conversion. 
  - Full range target: 8-16 bits internal calculation is in 32-bit float.
  - Limited range target: a quicker, bit accuracy optimized integer calculation path.
* Not Fixed: Speed degradation when in-constructor GetFrame(0) (e.g. frame-property getter) 
  is used. Disable internal Cache object creation. Does not work in complex scripts, preparation 
  is 5-10 min instead of <1 sec. Investigation continues (Issue #476: https://github.com/AviSynth/AviSynthPlus/issues/476)
* Avoid MTGuard and CacheGuard creation if filter returns one of its clip parameter unaltered.
* Add some avx2 stuff to Layer and Invert
* Optimization: Overlay "Blend": aarch64 NEON optimization

20260203 3.7.5.r4483 (pre 3.7.6)
--------------------------------
* rst documentation update: RGBAdjust https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/adjust.html
* rst documentation update: ColorYUV https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/coloryuv.html
* optimization: add AVX2 TurnLeft/TurnRight/Turn180 (R/L: 1,5-3x speed).
* optimization: ConvertBits AVX2 integer->float
* optimization: ConvertToPlanarRGB(A): YUV->RGB add AVX2 (2-3x speed)
* optimization: ConvertToPlanarRGB(A): YUV->RGB 16 bit: a quicker way (1,5x)
* Fix: C version of 32-bit ConvertToPlanarRGB YUV->RGB to not clamp output RGB values.
* ConvertToPlanarRGB(A): add bits parameter to alter target bit-depth.
* ConvertToPlanarRGB(A): from YUV->RGB full range output: optimized in-process when bits=32, other cases call ConvertBits internally.
* Fix: Packed RGB conversions altering the bit-depth (e.g. rgb32->ConvertToRGB64() worked always in full range.
* Add more AVX512 resampler code. (WIP)
* Add more AVX512_BASE code paths (Resamplers)
* Build: add _avx512b.cpp/hpp pattern in CMake to detect source to compile with base (F,CD,BW,DQ,VL) flags.
  However AVX512_BASE itself is set only when AVX512_FAST found.
  For pre-Ice Lake (older AVX512) systems you can enable it with SetMaxCPU("avx512base+") and get the optimized AVX512_BASE functions.
* Build: add new architecture z/Architecture  

20260107 3.7.5.r44XX (pre 3.7.6)
--------------------------------
  * add AVX512 code path (tuning by DTL2020)
  
    - 32-bit float resamplers, verticals; horizontals up to kernel size 16.
    - 8-16-bit horizontal resamplers,

      - kernel size <= 4 and specific ratios; 300%+ !!
      - kernel sizes up to 8 and 16 and specific ratios.
    - 8-16-bit vertical resamplers

20260105 3.7.5.r4430 (pre 3.7.6)
--------------------------------
- add AVX512 code path to 8-16-bit horizontal resamplers, having kernel size <= 4 and specific ratios (DTL) 300%+ !!
- More Aarch64 (ARM64) NEON: 
  - add I8MM and SVE2_1 feature flags
  - add NEON optimization to TurnLeft/Right/180


20251225 3.7.5.r4403 (pre 3.7.6)
--------------------------------
- Fix: The `Animate()` function now explicitly clamps interpolated values to ensure they remain 
  strictly between the start and end range. Due to the high precision of 64-bit `double` introduced 
  in v3.7.5, intermediate calculations could slightly exceed the boundary (e.g., 360.00000000000006 
  when interpolating from 0 to 360.0 in 564 steps), requiring this clamp to prevent out-of-range errors.
  
20251223 3.7.5.r4400 (pre 3.7.6)
--------------------------------
- Resamplers, horiz. float, add back DTL2020's new quick algorithms for kernel size <= 4. Since MT is not their forte, use the generic resamplers if Prefetch > 1.
- AVX512 float resampler additions, optimize horizontal (kernelsize <= 8), add code for vertical (DTL2020)
- Fix an ApplyMessage regression not recognizing '\n' line ends of Authors.avs (since 20250831)

20251220 3.7.5.r4392 (pre 3.7.6)
--------------------------------
- "Info": Optimize AVX512 features display, group features, make a bit more compact
- "Info": add L2 cache size display
- "SetMaxCPU": add "avx512base" and "avx512fast" options to enable/disable AVX512 grouped features. see SetMaxCPU .
- ARM64 (aarch64) area:
  - "Info": add ARMV8-A features display (NEON, DOTPROD, SVE2)
  - Add ArmV8-A cpu feature detection (NEON, DOTPROD, SVE2) on ARM64 Windows/Linux/macOS builds. On Windows, only up-to DOTPROD can be detected due to OS limitations.
  - New CPU flags in cpuid.h and avisynth_c.h: CPUF_ARM_NEON, CPUF_ARM_DOTPROD, CPUF_ARM_SVE2
  - "SetMaxCPU": add "neon", "dotprod", "sve2" options to enable/disable ARM64 (aarch64) features.
- New CPU flags: cpuid.h and ``avisynth_c.h - added AVX512 group feature flags CPUF_AVX512_BASE and CPUF_AVX512_FAST (Ice Lake, usable AVX-512 since that point). - added many new AVX512 individual feature flags - added ARM64 feature flags CPUF_ARM_NEON, CPUF_ARM_DOTPROD, CPUF_ARM_SVE2 - CPUF_xxxxx flags are now 64 bit, replace enum with constexpr.
- CMakeLists.txt: avx512 compile flag support for gcc/clang ("fast" Ice Lake-like feature set).
- V12 interface: GetCPUFlagsEx returning 64 bit flags (too many AVX512 subfeatures to fit in 32 bit). C interface: avs_get_cpu_flags_ex. see GetCPUFlagsEx and GetCPUFlags
- V12 interface: L2 cache size query support. New entry in AvsEnvProperty: AEP_CACHESIZE_L2 (C++), AVS_AEP_CACHESIZE_L2 (C) to query L2 cache size in bytes with IScriptEnvironment->GetEnvProperty(). x86/x64 architecture only for now. See AvsEnvProperty .
- Refactor CMakeLists.txt:
  - Correct default of ENABLE_INTEL_SIMD for cross-compiling scenarios (e.g. ARM64 target on x86_64 host) Old logic relied on the host processor: ${CMAKE_SYSTEM_PROCESSOR}
  - Add back option to compile ARM64 builds with Visual Studio on Windows. On VS2026 even clangcl (LLVM) is supported out-of-box for ARM64 platform, easily cross-compilable way from an x64 machine.
  - VDubFilter: allow building on Windows only x86/x64 targets (and not for ARM64).
  - Fix LLVM/clangcl/Intel ICX compile warning: 'WIN32' macro redefined as "#define WIN32 /D_WINDOWS /W3 /GR /EHsc 1 ", when CMake injects a command-line macro wrongly and thus redefines WIN32 . The fix: converts global add_definitions("/D ...") and other option string magics into per-target target_compile_definitions() and target_compile_options(). Thus removing the accidental injection of ${CMAKE_CXX_FLAGS} into add_compile_options(), and prevents the WIN32 macro redefinition.
- Change video-framebuffer over-allocation from 16 to 64 bytes. Allocate 64 bytes more than needed for video frame buffer in order to be able to read 64 bytes safely with AVX512 without risking access violation on the last pixels of the frame.
- rst docs
  - Update GetCPUFlags, add GetCPUFlagsEx
  - Update CPU Feature Flags with AVX512 and ARM64 features
  - Update SetMaxCPU with AVX512 and ARM64 features
  - Update AvsEnvProperty with L2 cache size entry
  - Update Russian GPL notice in UTF-8 format


20251130 3.7.5.r4356 (pre 3.7.6)
--------------------------------
- v12 interface: inform plugins about the effective thread count after Prefetch() via cache hints:
  * ``CachePolicyHint::CACHE_INFORM_NUM_THREADS`` (C++)
  * ``AVS_CACHE_INFORM_NUM_THREADS`` (C)
  See https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/FilterSDK/Cplusplus_api.html#cplusplus-setcachehints
- Add CPUF_AVX512VNNI to CpuFlags, AVS_CPUF_AVX512VNNI to avisynth_c.h, optimize AVX512 features display in Info()
- Resamplers: optimize 32-bit float, kernel size <= 4 optimized H resampling by DTL2020
- Resamplers: optimizer 32-bit float vertical avx2 by DTL2020
- Update Russian GPL notice in UTF-8 format

20251122 3.7.5.r4335 (pre 3.7.6)
--------------------------------
- Fix #462: Report: "AviSynth scripts don't work in a folder with a Unicode name."
  Plugin autoload folders are internally stored in UTF-8, regardless of which Windows ANSI codepage is set.
- AddAutoLoadDir is utf8 friendly
  Script function: new utf8 bool (false) param, force utf8 input even on ANSI-only process
- ListAutoLoadDirs: new utf8 bool (false) param, force utf8 input even on ANSI-only process
- AddAutoLoadDir expands the appropriate UTF8-aware folders in windows SCRIPTDIR, MAINSCRIPTDIR, PROGRAMDIR
- Internal IScriptEnvironment2 AddAutoLoadDir and ListAutoLoadDirs interface assumes utf8 input and output.
  These macros: USER_PLUS_PLUGINS, MACHINE_PLUS_PLUGINS, USER_CLASSIC_PLUGINS, MACHINE_CLASSIC_PLUGINS
  are replaced with the relevant registry content (PluginDir and PluginDir+, etc.), which now can contain
  non-ANSI folder path characters.
- Overlay: native RGB support for add/subtract
- Overlay: 32-bit float support for add/subtract
- Overlay: provide error message when 32-bit float is not supported for the specific mode.
- rstdoc: update Overlay and change log
- add Visual Studio 2026's new solution format ".slnx" to .gitignore
- rstdoc: add build instructions for Visual Studio 2026

20250831 3.7.5.xxxxx
--------------------

- Build environment, Interface

  * introduce AVS_RESTRICT to avs/config.h (compiler invariant c++ __restrict)
  * AVX512: CMake to recognize *_avx512.* file pattern, add compiler specific AVX512 compile flags accordingly (foundation and bw extension assumed)
  * AVX512 support by conditional define. Define INTEL_INTRINSICS_AVX512 if avx512 modules are enabled (The conditional is undefined for non-intel arch., 32 bit, or for pre MSVC 2019 16.2 (19.22))
  * add .editorconfig
  * v12 interface: Global Lock support (https://github.com/AviSynth/AviSynthPlus/issues/444), mainly for plugins using common fftw3 library:
        env->AcquireGlobalLock, env->ReleaseGlobalLock (C++),
        avs_acquire_global_lock, avs_release_global_lock (C)
  * v12 interface: ApplyMessageEx supporting utf8 parameter. 

- Bugfixes

  * Fix #448: Resolved an issue where MT_MULTI_INSTANCE filters using relative paths (e.g. "video.mp4" or "../image.png") failed under Prefetch() when used in imported scripts from different directories. The problem occurred because new thread instances did not inherit the original working directory, causing path resolution to fail. Now, the current directory is captured at filter instantiation and passed to worker threads, ensuring consistent path resolution.
  * Fix #456: "Reverse" corrupts 24-bit audio (https://github.com/AviSynth/AviSynthPlus/issues/456)
  * Fix BDF font rendering when it contains variable width characters like mixed Latin and CJK. Preparing feature request #446 (https://github.com/AviSynth/AviSynthPlus/issues/446)

- WIP: resampler internals, special cases, avx512

20250427 3.7.5.xxxx
-------------------
- SIMD C module added. Non x86 benefits. Integer C code llvm benefits on x86. Float C code benefits even for MSVC.
- Resizers again. C code, Stepped back float vertical, quicker integer verticals, code integration, etc..
- How-to-Build on Raspberry Pi 5 with llvm description

Giga-benchmarks. Built and measured at least 1000 times.

Benchmarks.

  SetMaxCPU("none")
  #SetMaxCPU("SSSE3")
  #SetMaxCPU("AVX2")
  ColorbarsHD(200,200, pixel_type="YUV444P8") # P8, P10, P16, PS

  wmul=2 # >1: horizontal resizer test
  hmul=1 # >1: vertical resizer test

  avs=LanczosResize(width*wmul, height*hmul, taps=16)
  avsr=z_ConvertFormat(width=width*wmul, height=height*hmul, resample_filter="lanczos", filter_param_a=16)
  fmtconv=fmtc_resample(w=width*wmul, h=height*hmul, kernel="lanczos", taps=16)
  avs

Figures in general has no place in source code but it is useful to have a clue 
and see the huge differences between compilers and code variants.
Also, only mazochists want to test integer optimization with MSVC (x86). Wasted time.
Use llvm on Arm, clangcl/llvm on Windows x86.

Horizontals                Hor+Vert    Verticals
 [8]  [10-14]  [16]  [32]  [8]  [10]   [8]  [10-14] [16] [32]
 177     170    101  208               262   486    417   217    C-RaspberryPi5 gcc 12.2 (code variant)
 137     469     88  208                                         C-RaspberryPi5 gcc 12.2 (code variant)
 227     218    147  178                                         C-RaspberryPi5 gcc 12.2 no vector attrib ??! Quicker than vector attrib version gcc not recommended
 416     611    579  404    128  186   362   609    556   624    C-RaspberryPi5 llvm 14 vector attrib
  90     185     94  403                                         C-RaspberryPi5 llvm 14 vector attrib + integer madd@H
 180     182    162          67        213   212    206   639    C-RaspberryPi5 llvm 14 no vector attrib
1230    1168   1129                                              C-ClangCl SSE2
1270    1238   1186                   1550  1555   1560  3670    C-ClangCl AVX2
1051    1126   1102                                              C-Intel ICX 2025 SSE2
1513    2355   1560 1128                                 1969    C-Intel ICX 2025 SSE4.2  smart madd!
2173    2620   1804 1283                                         C-Intel ICX 2025 AVX2    3.7.6 old tmp
1938    2413   1775 1061    442  453  1136  1126   1037  3511    C-Intel ICX 2025 AVX2
 212     188    187  264     73   64   223   195    198   268    C-MSVC SSE2     3.7.3 code
 417     463    360                    449   424    384   352    C-MSVC SSE2     3.7.4 code
 215     215     97  928     79   79   220   744     96  1951    C-MSVC SSE2 
 201     206     99                                              C-MSVC AVX2 
 597     631    651                                              C-Intel SSE4.2  3.7.4 code
1183    1193    889                                              C-Intel AVX2    3.7.4 code
5600                       2140                                  SIMD-avsresize (AVX2 or AVX512?)
2260                        840                                  SIMD-fmtconv (16 bit output for 8 bits) 
4578    2614   2560 2250   1490       4220  4534   3887  3570    SIMD-MSVC AVX2 3.7.3 (horizontal was memory-boundary unsafe)
3631    3505   3221 2344   1291 1354  3804  4466   3855  2260    SIMD-MSVC AVX2 3.7.4 Float vertical regression - no time to finish
3720    3478   3130 2385   1566 1480  5014  5288   5077  3810    SIMD-MSVC AVX2 + incrementing offsets in V, 20-25% gain in integer verticals
4730    4612   4233 2487   1390 1471  3792  4476   4380  3942    SIMD-ClangCl AVX2, verticals behind MSVC by surprise
2373    2181   1893 1306    868  723  2660  2137   2670  1886    SIMD-MSVC SSSE3 + incrementing offsets in V, 20-25% gain in integer verticals
2294    2979   2595 1460    859  976  2623  2865   2625  1962    SIMD-Intel ICX 2025 SSSE3
4395    4616   4160 2570   1664 1720  5110  5870   5085  2999    SIMD-Intel ICX 2025 AVX2 Surprisingly slow at vertical float FIXME, slower than C :)

* float has different optimization: 8 pixels 2 coeffs
** on aarch64 the float benchmarks included a ConvertBits(8) at the end.

Non-x86 platforms are the focus of this comparison, as they lack SIMD optimized paths.
x86 platforms have their own SIMD optimized paths and do not use C.

Compilers can give totally different results even after some reordering of the code,
See gcc aarch64: the 8 bit case dropped to 2/3 speed while 16 bits increased by a factor of 250%
depending on where I put a line.

Considerations for aarch64 (Armv8a, includes neon, e.g. RPi5 with gcc 12.2, llvm 14.0.6)
- gcc is not recommended, their vectorizer is either broken or not yet ready.
  Using vector attribute gave slower code.
- llvm gave consistent fast results.
- Vertical resampler: aarch64 + GCC, (8-16 bits) the 4-pixel 4-coefficient version performs best.

On x86 platforms MSVC is unusable regarding integer vectorization, the more the code helps to
recognize vectorization patterns the slower assembly it produces, e.g. horizontal resizer AVX2 16 bit: 
MSVC 99 fps, MSVC+clangcl: 1186 fps, Intel+LLVM: 1775 fps. Joke.

MSVC on x86 is only capable of vectorizing 32 bit float code, and even then it is not the fastest.
There is no reason to not use clangcl for x86 Visual Studio builds. It comes officially with VS2022 for free.

20250420 3.7.5
--------------

https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/changelist375.html

Hotfix release for YtoUV and non-x86 platforms

- CMakeLists.txt: if CMAKE_BUILD_TYPE isn't set, use Release
- Update build.yml, retire unsupported 20.04, add 24.04
- Fix an llvm syntax warning.
- rstdoc: update change log
- Bump to IF v11.1: Fix AVS_Value 64 bit data member declaration for 64 bit non Intel (X86_X64) systems.
- rstdoc: open 3.7.5 change log, add Raspberry pi stuff to posix.
- Fix gcc compilation warning
- Fix: resizer crash for non-intel (e.g. aarch64), regression in 3.7.4
- Fix #434: YtoUV crash, regression since 61d2c9a
- Add pkgconf->cmake detection fallback message for SoundTouch
- avisynth+_arm64.iss: assorted fixups
- plugins/CMakeLists.txt: fix VDubFilter build check
- Remove upx.exe from the source tree

20250324 3.7.4
--------------

- Released
https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/changelist374.html
and
https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/FilterSDK/FilterSDK.html#what-s-new-in-the-api-v11

20250323 3.7.3 r4xxx
--------------------

Resizers:
  - ideas and some code imported from the excellent ""fmtconv" image format converter.
    (https://gitlab.com/EleonoreMizo/fmtconv) namely edge condition handling and 
    respecting chroma position.
  - Fix: Resizers chroma shift if not chroma is not center-positioned (respect _ChromaLocation, and "placement" parameter)
    (Until now Avisynth was resizing the chroma with the same center position like luma.)
  - read "_ChromaPlacement" frame property (but not write it)
  - "keep_center" parameter
  - "placement" parameter
  - Resizers C implementation: more vectorizer compiler friendly code (1.5 - 2.5 speed, still slooow)
  - Quicker SSE2 horizontal and vertical resizer
  - Fix possibly memory overread - generally rewritten resizer codebase ==>
  - [Un-optimization]: minor speed decrease in other resizers' performance, due to healing a hidden 
    possibility which would allow over-addressing the scan-lines and frame buffer. No wonder the old
    code, which checked nothing, did well. IMHO the code is still quick.
  - Resizers: allow arbitrary dimensions; the filter "support" size does not limit usability, no more
    "image height is too small for this resizing method"-like error messages.

  New Parameters:

  - "placement": Specifies chroma placement, with options such as "auto", "mpeg2", "center", etc., 
    similar to ConvertToXXXX and Text. The default is "auto", which reads the frame property 
    _ChromaLocation for 420, 422, and 411 formats.
    The chroma placement is ignored when "keep_center" is set to False or in PointResizeFilter.
    Does not write new _ChromaLocation parameter.
  - "keep_center" (boolean, default: true) 
    If true, the chroma shift from "placement" is now considered when resizing chroma.
    fmtconv mentiones that this must be false for convolution filter use, when no resize and "force" is not 0

  The positions of the sampling points are relative to the frame's top/left border in plane coordinates.
  For reference, the frame border is at 0.5 units of luma from the first luma sampling point, 
  meaning the luma sampling point is at the pixel's center.
  For more information, visit this link. http://www.mir.com/DMG/chroma.html

  Stupid example
    ColorBarsHD(1024,768)
    ConvertToYV16()
    PropSet("_ChromaLocation", 0) # 0 left
    ConvertToRGB32()
    ConvertToYV12(chromaoutplacement = "left")
    propShow()
    GaussResize(width*3, height*3) # keepc=true, placement="auto"
    GaussResize(width*3, height*3, placement="auto") # the new default, read frame props
    GaussResize(width*3, height*3, placement="bottom") #center, top, etc visible differences in chroma
    GaussResize(width*3, height*3, placement="center") #legacy Avisynth worked like this
    GaussResize(width*3, height*3, keepc=false) #dont keep pixel center, not even for the luma

AddBorders, LetterBox

  The resizer area is +/- (r + ceil(filter.support())
  The internal blurring resizers take the chroma placement into account (_ChromaLocation frame prop)

20250314 3.7.3 r4246
--------------------
- AddBorders and LetterBox: add transient filtering See :doc:`AddBorders <corefilters/addborders>`.
- new filter: MultiOverlay. Bulk copy-paste from clips. See :doc:`MultiOverlay <corefilters/multioverlay>`.

20250311 3.7.3 r4241
--------------------
- Animate: Custom function option
- Animate: more precise granularity for integer interpolation, allow 64 bit input
- Animate: add proper rounding for integer interpolation
- Resizers: add "force" integer parameter to force the resizing process even if Avisynth decided it's not needed
- GaussResize: add "b" and "s" parameters See :doc:`Resize Filters <corefilters/resize>`.

Merged Windows on ARM-related fixes:
- docs: miscellaneous updates for external dependencies guide
- CMakeLists.txt: use extended policy version requirements
- Restore AVS_VERSION define
- plugin/CMakeLists: add CMake detection fallback for SoundTouch
- buildsystem: restrict use of MSVC to x86(-64) only
- PluginManager: indent cosmetics for clarity
- PluginManager: only enable +GCC plugindir registry entries on X86
- avs/config.h: add defines to separate X86 and ARM Windows variants
- plugins/CMakeLists.txt: restrict VDubFilter to x86(-64)
- WinInstaller: add InnoSetup script for Windows on ARM
- Shibatch: check for GCC or Clang for MulDiv under MinGW

20250309 3.7.3 r4217
--------------------
Expr: implement tanf in JisASM

  Benchmark script
  
    BlankClip(1000,1280,720,pixel_type="Y8")
    # swipes the range between -Pi to +Pi
    s = "sxr 2 * 1 - 3.14159254 * 1 * tan 10 * 128 +"
    # swipes the range between -5Pi to +5Pi
    # s = "sxr 2 * 1 - 3.14159254 * 5 * tan 1 0 * 128 +"
    a= Expr(s,  optSSE2 = false, optAVX2=false, OptVectorC=False)
    b= Expr(s,  optSSE2 = false, optAVX2=false)
    c= Expr(s,  optSSE2 = True, optAVX2=false)
    d= Expr(s,  optSSE2 = True, optAVX2=True)

    a # or b or c or d

  Results:

                       MSVC Intel ICX LLVM
    SinglePixel C    :  48   66 [fps]
    Vector friendly C: 122  175
    JitASM SSE       :    345  (same for both)
    JitASM AVX       :    727  (same for both)


20250306 3.7.3 r4212
--------------------
Expr: Rewrite the C (non-Intel-JIT) path to support vectorization, if the compiler is capable.

    I created this for non-Intel platforms where the (Intel SSE2-AVX2) JIT compiler does not work.

    Even if the compiler is not very advanced (MSVC khhhhmm..) this approach is faster because it 
    has less overhead when interpreting the instruction flow. It processes 16, 8, 4, and 1 floats
    when handling the horizontal line, taking the largest chunks it can then finishing the rest
    with the smaller ones.

    Benchmarks (x64 bit). For comparison, I also provide the JIT results. 

    Script (optSSE2 = false disables JIT):
    
        # Mandelbrot
        ColorBarsHD()
        a="X dup * Y dup * - A + T^ X Y 2 * * B + 2 min Y^ T 2 min X^ "
        b=a+a
        c=b+b
        blankclip(width=960,height=640,length=1600,pixel_type="YUV420P8")
        Expr("sxr 3 * 2 - -1.2947627 - 1.01 frameno ^ / -1.2947627 + A@ X^ syr 2 * 1 - 0.4399695 "
        \ + "- 1.01 frameno ^ / 0.4399695 + B@ Y^ "+c+c+c+c+c+b+a+"X dup * Y dup * + 4 < 0 255 ?",
        \ "128", "128",optSSE2 = false, optAVX2=false) # optVectorC=true default

    MSVC: Microsoft VC, actual VS2022 version.
    Intel: Intel C++ Compiler 2025 - LLVM based, aka ICX.

    "Base" means the instruction set is not specified: SSE2 is the minimum for x64. 

    Compiler/Settings                      VectSize  FPS  
    -------------------------------------- ---------- -----
    MSVC debug                             1         0.27 
    Intel (base + optional AVX2 paths)     1         1.01 (! Mixed instruction set support, slow) 
    MSVC Base                              1         1.71 VectorSize=1, not optimal :)
    MSVC old single variable C:            -         2.82 
    Intel old single variable C:           -         2.90 
    MSVC Base                              16        4.47 (initial Proof of Concept version) 
    MSVC AVX2                              16        4.59 (initial PoC version) 
    MSVC Base                              16        5.94 
    MSVC AVX2                              16        6.04 
    Intel Base                             16        6.29 (initial PoC version) 
    Intel AVX2 optional AVX512 -Qax:AVX512 16        12.60 (! Mixed instruction set support, slow)
    Intel Base                             16        14.70 
    Intel AVX2                             16        19.20 
    Intel AVX512                           16        20.10 
    MSVC JIT SSE2                          2x4       59.00 (dual lanes, XMM regs)
    MSVC JIT AVX2                          2x8       128.00 (dual lanes,YMM regs)

    In this test, where dual processor optimization was enabled, Intel performed poorly (though 
    it still achieved twice the speed of MSVC). It seems that dynamically dispatching code fragments
    to different instruction sets incurs significant overhead.

    Conclusion: 
    
    We should better avoid builds mixed-code sets.
    Since AVX2 has been generally supported for at least ten years, creating a non-mixed 
    AVX2-only compilation is a reasonable enhancement.
    
    Looking at the numbers, achieving one-third the speed of the old SSE2 JIT, which we considered 
    fast, is quite impressive. Even x86/x64 users can benefit from this speedup. If the Expr contains
    specific trigonometric functions (tan, asin, acos, atan) that have no JIT implementation, then 
    Avisynth cannot use JIT and falls back to the C implementation.
    
    Expr has now a new debug parameter: bool optVectorC (default true) which C code to run if non-JIT is used.

20250304 3.7.3 r4210
--------------------
- New: frame property copy/delete/show name filtering: add wildcard and regex support

  propDelete and propCopy: allow "*" wildcard or even regex (start with "^", end with "$") in property name list
  propShow: new parameter: "props" string or array of string. If given, no "Number of keys" header is shown.

  propShow() # display all properties, with header
  propShow(props="*", align=2) # display all properties, no header, bottom center
  propShow(props="_*", align=8) # display properties starting with "_", top center
  propShow(props="^[^_].*$", align=9) # display properties NOT starting with "_", , top right corner

  PropDelete("_*") # deletes all properties starting with "_"
  b=b.PropCopy(a, merge=true, props=["*1","*2"]) # merge props from 2nd clip to 1st, frame props ending with 1 or 2

  https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/syntax/syntax_internal_functions_frame_properties.html

20250302 3.7.3 r4206
--------------------
- Change all references to avisynth.org to avisynth.nl (source and doc)
- Remove the duplicated and outdated FilterSDK htmls from source tree. We have them in rst source.
- Fix #429 CPU-CUDA transfer would copy less bytes than vfb data_size
  (Builds with CUDA device support are not official, mainly experimental)
- C Interface: implement API for all getter/setter/typecheck for AVS_Value
  Setters are all accept AVS_Value by reference, like avs_set_to_clip did so far. (unlike avs_new_xxx inline helpers, which returns AVS_Value directly)
  
  avs_val_defined = avs_defined
  avs_val_is_xxx = avs_is_xxx
  avs_set_to_xxx ~ avs_new_value_xxx
  avs_set_to_void = AVS_void constant direct assignment
  avs_get_as_xxx = avs_as_xxx
  avs_get_array_size = avs_array_size
  avs_get_array_elt = avs_array_elt
  
  Example usage:
  
      AVS_Value x;

      bool val_b, val_b2;
      avs_set_to_void(&x);
      val_b = avs_val_defined(x);
      printf("defined test. defined (no) = %d\n", val_b);
      avs_set_to_double(&x, 1.0);
      val_b = avs_val_defined(x);
      printf("defined test. defined (yes) = %d\n", val_b);

      bool expected_b = true;
      avs_set_to_bool(&x, expected_b); val_b = avs_val_is_bool(x);
      printf("bool test. is_bool = %d, val (%d) = %d\n", val_b, expected_b, avs_get_as_bool(x));

      int expected_i = -12;
      avs_set_to_int(&x, expected_i); val_b = avs_val_is_int(x);
      printf("int test. is_int = %d, val (%d) = %d\n", val_b, expected_i, avs_get_as_int(x));

      int64_t expected_l = 0x80000000ULL; // if int: negative
      avs_set_to_long(&x, expected_l); val_b = avs_val_is_int(x); val_b2 = avs_val_is_long_strict(x);
      printf("long test. is_int = %d, is_long_strict = %d, val (%"PRId64") = %"PRId64"\n", val_b, val_b2, expected_l, avs_get_as_long(x));
      avs_release_value(x); // necessary for int64_t (32 bit systems)

      float expected_f = 3.141592653589793f;
      avs_set_to_float(&x, expected_f); val_b = avs_val_is_float(x); val_b2 = avs_val_is_floatf_strict(x);
      printf("float test. is_float = %d, is_floatf_strict = %d, val (%.16f) = %.16f\n", val_b, val_b2, expected_f, avs_get_as_float(x));

      double expected_d = 3.141592653589793;
      avs_set_to_double(&x, expected_d); val_b = avs_val_is_float(x); val_b2 = avs_val_is_floatf_strict(x);
      printf("double test. is_float = %d, is_floatf_strict = %d, val (%.16f) = %.16f\n", val_b, val_b2, expected_d, avs_get_as_float(x));
      avs_release_value(x); // necessary for double (32 bit systems)

      const char *expected_s = "Hello";
      avs_set_to_string(&x, expected_s); val_b = avs_val_is_string(x); val_b2 = avs_val_is_error(x);
      printf("string test. is_string = %d, is_error = %d, val (%s) = %s\n", val_b, val_b2, expected_s, avs_get_as_string(x));

      AVS_Clip *dstclip2;
      dstclip2 = avs_copy_clip(DestClip);
      avs_set_to_clip(&x, dstclip2);
      val_b = avs_val_is_clip(x); val_b2 = avs_val_is_error(x);
      printf("clip test. is_clip = %d, is_error = %d\n", val_b, val_b2);
      AVS_Clip *clipback = avs_get_as_clip(x, Env);
      avs_release_clip(clipback);
      printf("released clipback\n");
      avs_release_value(x);
      printf("released clip-type AVS_Value\n");
      avs_release_clip(dstclip2);
      printf("released dstclip2\n");

      AVS_Value tmp[2]; avs_set_to_int(&tmp[0], 111); avs_set_to_double(&tmp[1], 3.141592653589793);

      // C array
      AVS_Value args = avs_new_value_array(tmp, 2);
      // no release, args links directly to C allocated tmp
      printf("len = %d, [0] = %"PRId64", [1] = %lf\n", avs_get_array_size(args), avs_get_as_long(avs_get_array_elt(args, 0)), avs_get_as_float(avs_get_array_elt(args, 1)));
      // Avisynth array, array is allocated, elements of tmp are copied
      AVS_Value args_newarray;
      avs_set_to_array(&args_newarray, tmp, 2);
      printf("newarr len = %d, [0] = %"PRId64", [1] = %lf\n", avs_get_array_size(args_newarray), avs_get_as_long(avs_get_array_elt(args_newarray, 0)), avs_get_as_float(avs_get_array_elt(args_newarray, 1)));

      avs_release_value(tmp[0]);
      avs_release_value(tmp[1]);

      AVS_Value argscopy;
      avs_copy_value(&argscopy, args_newarray);

      avs_release_value(args_newarray); // necessary for Avisynth allocated arrays
      printf("args_newarray released\n");

      printf("argscopy len = %d, [0] = %"PRId64", [1] = %lf\n", avs_get_array_size(argscopy), avs_get_as_long(avs_get_array_elt(argscopy, 0)), avs_get_as_float(avs_get_array_elt(argscopy, 1)));

      avs_release_value(argscopy);
      printf("argscopy released\n");

      avs_release_value(args_newarray);
      printf("args_newarray released again (crash!)\n");

      avs_release_value(args);
      printf("C array args released (crash!)\n");

  Output
  
    defined test. defined (no) = 0
    defined test. defined (yes) = 1
    bool test. is_bool = 1, val (1) = 1
    int test. is_int = 1, val (-12) = -12
    long test. is_int = 1, is_long_strict = 1, val (2147483648) = 2147483648
    float test. is_float = 1, is_floatf_strict = 1, val (3.1415927410125732) = 3.1415927410125732
    double test. is_float = 1, is_floatf_strict = 0, val (3.1415926535897931) = 3.1415926535897931
    string test. is_string = 1, is_error = 0, val (Hello) = Hello
    clip test. is_clip = 1, is_error = 0
    released clipback
    released clip-type AVS_Value
    released dstclip2
    len = 2, [0] = 111, [1] = 3.141593
    newarr len = 2, [0] = 111, [1] = 3.141593
    args_newarray released
    argscopy len = 2, [0] = 111, [1] = 3.141593
    argscopy released
    (crash) and (crash)


20250224 3.7.3 r4198
--------------------
- C Interface: Add avs_add_function_r as an alternative to avs_add_function, allowing the callback to 
  return the result via a by-reference AVS_Value parameter instead of returning the AVS_Value as a struct. 
  (Use case from Python)

- Fix #426: TimeStretch named parameter rate not found in a simple

    a=last
    TimeStretch(a, rate=1.11)

  The erroneous message would be displayed in any function under the following conditions:
  - The function is autoloaded (with direct LoadPlugin("TimeStretch.DLL") it worked).
  - Multiple parameter versions exist.
  - A named argument is provided.
  - Unnamed parameters are also provided.

20250214 3.7.3 r4193
--------------------

- Fix: ScriptClip and other runtime functions / frame prop read would crash if called from C or 
  Avs2.5 plugin's IScriptEnvironment, which would happen is there is a C plugin within ScriptClip 
  (Emulgator-RIFE script, thx)
- Interleave: internal clips - code reorg, I think nothing is affected, but maybe yes (see #386 as well)
- Fix: audio cache would overflow over int sized count and position differences
- Fix: "Info" overflowed and displayed negative hours/minutes/audio length at longer clips, use int64

20250208 3.7.3 r4178
--------------------
- LCase: another fix as needed after 4176 changes

20250207 3.7.3 r4177
--------------------
- C header API header fix after the recent big changes

20250207 3.7.3 r4176
--------------------
- Fix 20240417 regression: RevStr, UCase, LCase went wrong at string cache introduction

20250206 3.7.3 r4173
-------------------------
- API v11: 64 bit long and double
- 64 bit related changes in script syntax
- Saturated int and float frame property readers, data type hint (VS API 4 backport)
- C API: move more inline functions to API
see online docs for changes.

20250105 3.7.3 post ??
----------------------
- Fix #421: add safety checks to SuperEQ to match SSRC
- Fix #418: ShowSMTPE/ShowTime alignment - NO_WIN_GDI case (e.g. Posix)
- Bump year to 2025
- Posix: Detect additional plugindirs from LD_LIBRARY_PATH environment variable
- avisynth.h: add ListAutoloadDirs() to internal interface declarations
- #413 Add ListAutoloadDirs() script function returing a LF delimited string with directory list.
- Use system installs of DevIL and SoundTouch on all platforms, remove in-tree binaries/code
- SubTitle to accept real LF (``\r``) or CR LF (``\r\n``) control characters for line break.
- Fix FadeIn, which behaved like FadeIn2
- Config: add LOONGARCH support
- SoundTouch: Increased the max number of channels to 32ch from the old limit of 16ch.
- Make configurable user plugindir more robust.
  There was no need for it to use ENV${HOME} in CMakeLists.txt,
  when the usage of $HOME/.avisynth in the autoload defaults already
  used a more robust tactic to find the value of $HOME. Switch
  USER_AVS_PLUGINDIR_LOCATION to the same method.
- Posix: Detect additional plugindirs from LD_LIBRARY_PATH environment variable
- #413 Add ListAutoloadDirs() script function. Returns a string with LF (\n) separated 
  directory list which can be displayed with Text for example.
- Update plugins section in rst docs.
- Intel C++ Compiler 2025 support in CMakeList.txt, update compile_avsplus.rst online docs


20240417 3.7.3 post ??
----------------------
- Add "ArraySort" which sorts an 1D array in ascending order. supported types: bool, string and numbers (integers or floating point)
  Strings are sorted as case sensitive (strcmp).
  
    a = ["banana", "apple", "lemon", "aardvark"]
    b = arraySort(a)
    for (i=1, ArraySize(b)) {
      SubTitle(Format("Element i={i} = {0} ", b[i-1] ), x=0, y=i*20)
    }

    a = [7, 3.1, 5.1, 4, 7, 9.0]
    c = arraySort(a)
    for (i=1, ArraySize(c)) {
      SubTitle(Format("Element i={i} = {0} ", c[i-1] ), x=300, y=i*20)
    }

- [no upstream commit yet] test build to avoid unwanted growth of memory consumption by recognizing the change in frame access pattern (order of forward/backward)
  https://github.com/AviSynth/AviSynthPlus/issues/379
- [no upstream commit yet] accessing frame #0 does not affect prefetch frame access 
  pattern recognition (frame #0 is usually requested for clip-property-like frame 
  properties)
- [no upstream commit yet] requesting the same frame again does not affect 
  frame access pattern recognition in prefetch procedure
- Improve:
  Internal string heap to recognize duplicate string constants and store them only once on the ever-growing Avisynth heap.
  Primarily prevents adding the same string constants from a ScriptClip in each frame, but helps in the done-once-per-script parsing phase as well.
  https://github.com/AviSynth/AviSynthPlus/issues/389
- Fix SetLogParams defaults. Now if parameters are omitted then stderr and LOG_INFO is used as documentation says.
  mentioned in #391
- #392 "break" and "continue" in for-next and while loops


20240131 3.7.3 post 14
----------------------
- Fix corrupt Turn functions when a planar RGB turn would be followed by a YUV Turn.
  Regression since TurnXXXX supports planar RGB (2016.08.23; probably since r2081 commit dba954e2de0c9c6218d17fc5c4974f4c28b627c3)
  See VooDooFX's AvsInPaint problem at https://forum.doom9.org/showthread.php?p=1996653#post1996653

(20240124 3.7.3 post 12)
- (temporary fix for VS2022 17.8.4 compiler bug)
- Fix #386: Interleave to call plugin destructor like StackXXXX (memory leak in case if script errors)

(20240118 3.7.3 post 11)
- Bump year to 2024, yeah :)
- Fix #384: Planar RGB source ShowBlue and ShowGreen was swapped.
- rst docs update
  - Syntax sections
    - general list
      https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/overview.html#avisynth-syntax
    - The full Avisynth grammar, as appears at Avisynth.nl, updated function objects, arrays
      https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/syntax/syntax_the_full_grammar.html
    - script variables - escaped string literals
      https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/syntax/syntax_script_variables.html
    - control structures if-else, do-while, for-next
      https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/syntax/syntax_control_structures.html
    - internal functions (most of its subsections), frame props, debug functions, multithreading
      https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/syntax/syntax_internal_functions.html
  - block statements, added if-else, do-while, for-next
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/script_ref/script_ref_block_statements.html
  - Arrays
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/script_ref/script_ref_arrays.html
  - Import, refresh, add utf8
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/import.html
  - ShowAlpha/ShowGreen/.. etc.
    https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/showalpha.html
(20231219 3.7.3 post ??)
- rst docs: Conditional filters, Runtime functions
  https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/conditionalfilter.html
  https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/conditionalreader.html
- Fix: allow use of "local" in ConditionalSelect string version (fixed wrong function signature)
- DirectShowSource "utf8" bool (default false) parameter to accept filename in utf8 encoding
- (#366):
  "propShow" add further parameters, like in "Text".
   string "font", int "text_color", int "halo_color", bool "bold", float "x", float "y", int "align"

  full signature: c[size]i[showtype]b[font]s[text_color]i[halo_color]i[bold]b[x]f[y]f[align]i

  font default: "Terminus" (can also be: "info_h")
  bold default: false
  x, y default: depending on the "align"
  align default: 7 (top left)  valid values 1-9 (see your numeric keyboard)
  halo color MSB = FF (e.g. FF000000) -> no outline + semi transparent background
                   FE (e.g. FE000000) -> outline + semi transparent background
                   01 (e.g. 01000000) -> no outline + normal display
                   00 (e.g. 00000000) -> outline + normal display

  propShow(align=1, halo_color=$FF000000)
  propShow(size=6,bold=true, align=3, halo_color=$FE000000)  
  propShow(size=16,bold=true, align=5, halo_color=$00000000)
  propShow(font="info_h", align=9, halo_color=$01000000)
  See https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/propShow.html
- New: "Info" new parameter
    bool "cpu" (true)
  If set to false, displaying CPU capabilities is disabled
- Enhancement: "Info" displays partially visible lines as well.
- (#366)
  "Info" new parameters, similar to SubTitle/Text: 
  int "align"  (default 7: top left)
  float "x"    (default 4 for top left, screen center or right otherwise)
  float "y"    (default 0 for top left, screen center or bottom otherwise)
  See https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/corefilters/info.html
- Fix #368 (https://github.com/AviSynth/AviSynthPlus/issues/368)
  Make proper vertical alignment for multiline text (containing "\n" and parameter "lsp" is defined) 
  in Subtitle and Text when vertical alignment is set to bottom (align=1,2,3) or center (4,5,6).
  See also https://forum.doom9.org/showthread.php?t=185145
  Note 1: The "\n" after the last line does not result in an empty bottom line, so both "Line1" and "Line1\n" are one-line texts.
- Fix: "Text" use "lsp" parameter the same way as in SubTitle: in 1/8 pixel units, not in 1 pixels.
  Historically "lsp" in SubTitle is measured in 1/8 pixels, so "lsp"=8 means 1 pixels.
- Fix: "Text" vertical alignment position would be wrong for multiline strings containing even number of lines.
- Fix #365 (https://github.com/AviSynth/AviSynthPlus/issues/365)
  Avisynth 2.5 plugins when NICE_FILTER would crash with "invalid response to CACHE_GETCHILD_AUDIO_MODE".
  Bug appeared since reintroducing audio cache in 3.7.3.
- Fix #370: array size assert error in ConvertToYUY2 when internally ConvertTo422 is called.
  Reason: ConvertToYUV422 has one more parameter (ChromaOutPlacement) than ConvertToYUY2 has
- Issues mentioned in #354 https://github.com/AviSynth/AviSynthPlus/issues/354 
  - Leave _ColorRange frame property as-is, when using matrix names "PC.709" or "PC.601", 
    for example in ConvertToRGB32.
    Formerly _ColorRange property would always set to 0 (full range), even if a limited range 
    clip (e.g. ColorBarsHD) was inputted. Now we act as the specification 
    ( http://avisynth.nl/index.php/Convert ) says: 
    "PC.601 and PC.709 keep the range unchanged, instead of converting between 0-255 RGB 
    and 16-235 YUV, as is the normal practice."
    Now ColorBarsHD().ConvertToRGB32(matrix="PC.601").propShow()
    would display "_ColorRange=1 (limited)", since ColorbarsHD's output is limited as well.
  - Studio RGB (limited) range will now be recognized (through _ColorRange=1) and utilized in 
    conversions from RGB, such as in GreyScale, ConvertToY, ConvertToYUVxxx (latter fixed in test5).
    When input or output would require it, rgb offset of 16 (or scaled equivalents) is used 
    for supporting limited range rgb (similar to Y offset=16 used at limited range YUV conversions)
    (added in post/test4, but a StudioRGB->YUY2 bug was fixed in 3.7.3post test11 20240118)

20230715 3.7.3
--------------
- Fix speaker mask storage which accidentally cut off 4 bits  
**test11**
- Add "bold"=true (linux/NO_WIN_GDI: false), "italic"=false, "noaa"=false parameters to 
  "ShowFrameNumber", "ShowCRC32", "ShowSMPTE", "ShowTime" filters.
  As noted below, "italic" and "noaa" parameters are ineffective in NO_WIN_GDI builds (e.g. Linux)
- Add "noaa" parameter to SubTitle and Info. Setting it true will disable antialiasing.
  Useful when someone would use "VCR OSD Mono" as-is, without beautifying the outlines,
  as it as mentioned in https://forum.doom9.org/showthread.php?t=184627
- Address #358, plus "noaa"
  - add "bold", "italic" and "noaa" boolean parameters to "SubTitle" and "Info"
  - add "italic" and "noaa" boolean parameter to "Text" ("bold" already existed)
    "italic" and "noaa" is provided only to match the parameter list with SubTitle.

  SubTitle: to mimic former working method, defaults are "bold"=true, "italic"=false, "noaa"=false
  Text: "bold"=false (as before); "italic" is not handled at all, either true or false, it does not affect output. 
        "italic" and "noaa" parameters exist only because on non-Windows systems "Subtitle" is aliased to "Text"
        (Each Subtitle parameter must exist in "Text" as well)
- Fix #360: plane fill wrongly assumed that pitch is rowsize, which is not the case after a Crop
  It would result in crash e.g. in HistogramRGBParade, when an aligned Crop was immediately followed by a GreyScale().
- Enhancement: much quicker YV24 to RGB32/RGB24 conversion when AVX2 instruction set is supported. (+50% fps at i7-11700)
- UserDefined2Resize got an 's' parameter (to the existing b and c): support, default value = 2.3
  (following DTL2020's addition in jpsdr's MT resizer repo, UserDefined2ResizeMT filter)
  
  Now, as we have already three variable parameters to the optional chroma resamplers in ConvertToXX 
  converters, ConvertToXX family got a new float 'param3' parameter which is passed to UV resizer as 
  's', if "userdefined2" is specified as chroma resampler.
  If param3 is not used in a resizer but is defined, then it is simply ignored.
  Such as "ConvertToYV24" parameter signature: c[interlaced]b[matrix]s[ChromaInPlacement]s[chromaresample]s[param1]f[param2]f[param3]f
  e.g.: ConvertToYV24(chromaresample="userdefined2", param1=126, param2=22, param3=2.25)
  
  see also description at **test6**, which was updated with this parameter as well.
  
  s (support) param - controls the 'support' of filter to use by resampler engine. Float value in valid range from
  1.5 to 15. Default 2.3. It allows to fine tune resampling result between partially non-linear but more sharper and less
  residual ringing (at low b and c values) and more linear processing with wider 'peaking' used. Setting too high 
  in common use cases (about > 5) may visibly degrade resampler performance (fps) without any visible output changes.
  Recommended adjustment range - between 2 and 3.
  
  Examples: 
  b=126 c=22 - medium soft, almost no ringing.
  b=102 c=2 - sharper, small local peaking.
  b=70 c=-30 s=2 - sharper, thinner 'peaking'.
  b=70 c=-30 s=2.5 - a bit softer, more thick 'peaking'. 
  b=82 c=20 - sharp but lots of far ringing. Not for using.

- Fix #350 ConvertXXX to accept YV411 clip's frame property _ChromaLocation set to 'left' 
  (and 'topleft' and 'bottomleft' which give the same result) instead of giving an error message.
- Fix #348 bitrol/bitror functions return incorrect results when first argument is negative.
  Regression since the asm code of Avisynth 2.6 classic was ported to C in Avisynth+ project.
- "Info": if channel mask exists, then 
  - its friendly name
  - otherwise the number of channels and the channel combinations
  is displayed under "AudioLength: x".

  e.g.
  SetChannelMask("stereo") --> "Channel mask: stereo"
  SetChannelMask("stereo+LFE") --> "Channel mask: 2.1"  because the combination resulted in another known channel combo name
  SetChannelMask("mono+LFE") --> "Channel mask: 2 channels (FC+LFE)" because the combination is unknown

- Add SetChannel parameter: channel string syntax: (similar to ffmpeg)
  a channel number followed by "c" for getting the default layout for a given number of channels.
  E.g. SetChannelMask("3c") will set "2.1" because this is the default choice for 3 channels
- Add SetChannel parameter: channel string syntax:
  a simple number is treated as the actual numeric mask.
  E.g. SetChannelMask("3") will set "stereo" because 3=1+2 that is "FL+FR" that is "stereo"
- SetChannelMask string version: If string is other than "" then its set to known. It has a single string parameter.
  SetChannelMask("mono") -> mask is known: "mono"
  SetChannelMask("")  -> mask is unknown
- Add "speaker_all" to accepted layout mask strings

- Fix possible crash of LLVM builds (clang-cl, Intel nextgen) on pre-AVX (SSE4-only) CPUs.
  (Prevent static initialization from avx2 source modules, which cause running AVX instructions on DLL load)
- ConvertToMono, GetLeftChannel, GetRightChannel: sets channel layout AVS_SPEAKER_FRONT_CENTER (mono)
- GetChannel, GetChannels, MergeChannels will set default channel layout if channel count is 1 to 8
  For defaults see VfW section below
- New Script function: SetChannelMask: string version. 

    SetChannelMask(clip, string ChannelDescriptor) (parameters compulsory, no names must be set) (test10)

  Accepts predefined channel string or channel layout names or their combination, in ffmpeg style.
  Numerical indexes or channel counts are not allowed.
  String is case sensitive!
  E.g. "stereo+LFE+TC" or "FL+LR" or "5.1(side)"
    "mono",
    "stereo",
    "2.1",
    "3.0",
    "3.0(back)",
    "4.0",
    "quad",
    "quad(side)",
    "3.1",
    "5.0",
    "5.0(side)",
    "4.1",
    "5.1",
    "5.1(side)",
    "6.0",
    "6.0(front)",
    "hexagonal",
    "6.1",
    "6.1(back)",
    "6.1(front)",
    "7.0",
    "7.0(front)",
    "7.1",
    "7.1(wide)",
    "7.1(wide-side)",
    "7.1(top)",
    "octagonal",
    "cube"
    "speaker_all"
  Individual Speaker Channels:
    "FL",  front left
    "FR",  front right
    "FC",  front center
    "LFE", low frequency
    "BL",  back left
    "BR",  back right
    "FLC", front left-of-center
    "FRC", front right-of-center
    "BC",  back center
    "SL",  side left
    "SR",  side right
    "TC",  top center
    "TFL", top front left
    "TFC", top front center
    "TFR", top front right
    "TBL", top back left
    "TBC", top back center
    "TBR", top back right
    
- AudioDub will inherit channel layout setting from the audio clip.
- VfW output channel guess (when ChannelMask is not specified) changed at some points.
  Default number of channels to channel layout guess was modified to match of ffmpeg
    3 channels: Surround to 2.1
    4 channels: Quad to 4.0
    6 channels: 6.1(back) to 6.1
  This follows ffmpeg defaults
  Present rules:
    const   chnls  name    layout
    0x00004 1      mono    -- -- FC
    0x00003 2      stereo  FL FR
    0x0000B 3      2.1     FL FR    LFE
    0x00107 4      4.0     FL FR FC --  -- -- -- -- BC
    0x00037 5      5.0     FL FR FC --  BL BR
    0x0003F 6      5.1     FL FR FC LFE BL BR
    0x0070F 7      6.1     FL FR FC LFE -- -- -- -- BC SL SR
    0x0063F 8      7.1     FL FR FC LFE BL BR -- -- -- SL SR

**test9**
- Add initial audio channel mask (channel layout) support (CPP and C interface, script function)
  It still belongs to V10 changes (there were only tests since then), but it can be discussed if not.
  Technically it is done by using another 18+2 bits in the Clip's VideoInfo.image_type field.
  Due to lack of enough bits in this VideoInfo field, the mapping between the original dwChannelMask 
  and Avisynth's internal values are not 1:1, but all information is kept however.
  This is because not 32 but only 18 (strictly: 18+1) bits are defining speaker locations, so
  the remaining bits of our existing 'image_type' field can be used for this purpose.
  Thus 20 new bits are occupied.
  - 1 bit: marks if channel mask is valid or not
  - 18 bits for the actually defined WAVE_FORMAT_EXTENSIBLE dwChannelMask definitions 
    (https://learn.microsoft.com/en-us/windows/win32/api/mmreg/ns-mmreg-waveformatextensible)
  - 1 bit for the special SPEAKER_ALL value

  Programmers can check AvsChannelMask and AvsImageTypeFlags in avisynth.h and avisynth_c.h

  - new C++ interface functions
    - Check for existence:
        bool VideoInfo::IsChannelMaskKnown()
    - Setting:
        void VideoInfo::SetChannelMask(bool isChannelMaskKnown, unsigned int dwChannelMask)
      Re-maps and stores channel mask into image_type, sets the 'has channel mask' flag as well
      Note: this data can be set independently from the actual NumChannels number!
    - Retrieving:
        unsigned int VideoInfo::GetChannelMask()
   
   - new C interface functions
       bool avs_is_channel_mask_known(const AVS_VideoInfo * p);
       void avs_set_channel_mask(const AVS_VideoInfo * p, bool isChannelMaskKnown, unsigned int dwChannelMask);
       unsigned int avs_get_channel_mask(const AVS_VideoInfo * p);
       
       Like when establishing BFF, TFF and fieldbased flags from 'image_type', technically 'image_type' can 
       be manipulated directly. See SetChannelMask and GetChannelMask in Avisynth source for 
       image_type <-> dwChannelMask conversion.
       
       I guess once ffmpeg will support it, it will read (or not read) channel masks such a way.

   - new Script functions
       bool IsChannelMaskKnown(clip)
       int GetChannelMask(clip)
       SetChannelMask(clip, bool known, int dwChannelMask) (parameters compulsory, no names must be set)
       SetChannelMask(clip, string ChannelDescriptor) (parameters compulsory, no names must be set) (test10)
       dwChannelMask must contain the combination of up to 18 positions or 0x80000000 for SPEAKER_ALL.

   VfW export rules (included the existing sequence)
     1.) OPT_UseWaveExtensible global variable must be 'true'
         or
         *new*new*new*
         if VideoInfo::IsChannelMaskKnown is true, then fill WAVEFORMATEXTENSIBLE struct
     2.) *new*new*new*
         Is channel mask defined in Avisynth's VideoInfo? (VideoInfo::IsChannelMaskKnown() is true)
         Yes -> return VideoInfo::GetChannelMask()
     3.) No-> (Channel mask not defined in VideoInfo, guess it or set from variable)
     3.1)Guess channel layout:
         For 0 to 8 channels there is a predefined 'guess map':
           #of channels dwChannelMask
           0            0,
           1            0x00004, // 1   -- -- Cf
           2            0x00003, // 2   Lf Rf
           3            0x00007, // 3   Lf Rf Cf
           4            0x00033, // 4   Lf Rf -- -- Lr Rr
           5            0x00037, // 5   Lf Rf Cf -- Lr Rr
           6            0x0003F, // 5.1 Lf Rf Cf Sw Lr Rr
           7            0x0013F, // 6.1 Lf Rf Cf Sw Lr Rr -- -- Cr
           8            0x0063F, // 7.1 Lf Rf Cf Sw Lr Rr -- -- -- Ls Rs
         
         For 9-18 channels: 
           sets first 9-18 bits in dwChannelMask
         Above:
           SPEAKER_ALL (dword msb bit is 1)
      3.2) if OPT_dwChannelMask global variable is defined and is different from 0, then use it.

      E.g. VirtualDub2 is using VfW, so after opening the script, ended with SetChannelMask(true, $0063F),
      one can check the value File|File Info menu, under "compression" line (e.g.PCM, chmask 63f).
      SetChannels does not check against NumChannels, so you can set the 7.1 constant for a stereo
      if you wish. Microsoft's documentation mentions the cases of what an application can do with 
      less or more than necessary defined speaker bits.
      
  - What to do about GetChannels, MixAudio, ConvertToMono? To be discussed.
    KillAudio will call SetChannelMask(false, 0), nevertheless.

**test8**
- Set automatic MT mode MT_SERIALIZED to 
  ConvertToMono, EnsureVBRMP3Sync, MergeChannels, GetChannel, Normalize, MixAudio, ResampleAudio
- Add back audio cache from classic Avisynth 2.6.
  Believe it or not, audio cache was never ported to Avisynth+
  - Make use of avisynth.h constants: CACHE_GETCHILD_AUDIO_MODE and CACHE_GETCHILD_AUDIO_SIZE: 
    Filters are queryed about their desired audio cache mode through their SetCacheHints (similarly to CACHE_GET_MTMODE).
  - Filters can answer CACHE_GETCHILD_AUDIO_MODE with 
    CACHE_AUDIO: Explicitly cache audio, X byte cache.
    CACHE_AUDIO_NOTHING: Explicitly do not cache audio.
    CACHE_AUDIO_AUTO_START_OFF: Audio cache off (auto mode), X byte initial cache.
    CACHE_AUDIO_AUTO_START_ON: Audio cache on (auto mode), X byte initial cache.
  - Default value is CACHE_AUDIO_AUTO_START_OFF.
  - Filters can specify the required cache size by returning CACHE_GETCHILD_AUDIO_SIZE.
    Default cache size is 256kB.
  - For custom audio cache querying example see EnsureVBRMP3Sync::SetCacheHints in source.
  How it works: 
  - Modes CACHE_AUDIO_AUTO_START_OFF (default) and CACHE_AUDIO_AUTO_START_ON are automatic modes.
    The decision whether the stream benefits caching or not - and how big the cache 
    size should be - is made upon continously gathering some statistics on the audio 
    stream requests (an internal score is maintained).
    - when strict linear reading is detected. why bother with a cache, 
      mode would finally changed to CACHE_AUDIO_AUTO_START_OFF.
    - When the requests are continously skipping chunks - a cache might not help; 
      go with CACHE_AUDIO_AUTO_START_OFF as well.
    - When the next sample request is within the cache size, a cache could help: 
      if audio cache was swithed off Avisynth would turn it into active caching by changing 
      the working mode to CACHE_AUDIO_AUTO_START_ON.
  - Modes CACHE_AUDIO and CACHE_AUDIO_NOTHING are explicitely enable/disable audio cache at a give size.

**test7**
- Fix Clang build AviSource crash on yuv422p10le UTVideo at specific widths (SSE2 or SSE4.1)
- #340: stop memory leak on propSet / MakePropertyWritable;
  A bit less memory/processing overhead in internal FrameRegistry as a side effect.
- #282: make 32-bit MSVC build to generate both decorated and undecorated export function names for C plugins
  C plugins built with mingw possibly expect decorated names.
- Expr: Add remaining stack element count to "Unbalanced stack..." error message.
- #306: Add ConvertToYUVA420, ConvertToYUVA422 and ConvertToYUVA444.
  Resulting clip is always YUVA:
  Alpha plane is kept if exists (even from packed RGB formats like RGB32/64), 
  otherwise filled with maximum transparency mask value.
  Parameters are the same like in ConvertToYUVYUVxxx versions.
- Update build documentation with 2023 Intel C++ tools. See Compiling Avisynth+ 
  https://avisynthplus.readthedocs.io/en/latest/avisynthdoc/contributing/compiling_avsplus.html
- CMakeLists.txt: add support for Intel C++ Compiler 2023.
- Enhanced performance in ConvertBits Floyd dither (dither=1) for 10->8, 16->8 and 16->10 bit cases
  by providing special function templates to allow compilers to optimize them much better.
  (Both Microsoft and Intel Classic 19.2 benefits, LLVM based clangCL and IntelLLVM compilers not)
- Fix crash when outputting VfW (e.g. VirtualDub) for YUV422P16, or P10 in Intel SSE2 optimization
  due to aligned SIMD write to an unaligned pointer - did not affect Microsoft builds.
  As seen in https://forum.doom9.org/showthread.php?p=1983343#post1983343

**test6**
- (#337) Add more resizers types by jpsdr's and DTL's idea: backport from https://github.com/jpsdr/ResampleMT
  
  SinPowerResize "cii[src_left]f[src_top]f[src_width]f[src_height]f[p]f"
  parameters like GaussResize: optional "p"
  Default: p=2.5
  
  SincLin2Resize "cii[src_left]f[src_top]f[src_width]f[src_height]f[taps]i"
  parameters like SincFilter or LanczosFilter: optional "taps"
  Default taps=15
  
  UserDefined2Resize "cii[b]f[c]f[s]f[src_left]f[src_top]f[src_width]f[src_height]f"
  parameters like BicubicResize, plus an 's' - support: Optional "b", "c" and "s"
  Default b=121.0, c=19.0, s=2.3
  ("s" parameter is available from 3.7.3 test10)
  
  and their equivalent for the ConvertToXXXX family:
  "sinpow",  "sinclin2" and "userdefined2"

  - Add "param1", "param2" and "param3" (since test10) to ConvertToXXXX where "chromaresample" parameter exists.
  Now it is possible to use chromaresample with nondefault settings.
  
  param1 will set 'taps', 'b', or 'p', while param2 sets 'c' parameter for resizers where applicable.
  param3 (since test10) sets 's' parameter for userdefined2 (UserDefined2Resize)

  b,c: bicubic (1/3.0, 1/3.0)
  b,c,s: userdefined2 (121.0, 19.0, 2.3)
  taps: lanczos (3), blackman (4), sinc (4), sinclin2 (15)
  p: gauss (30.0), sinpow (2.5)
  'param1', 'param2' and "param3" are always float. For 'taps' 'param1' is truncated to integer internally.
  When a resizer does not use one or more parameters they are simply ignored.

**test5**
- Add avs_video_frame_get_pixel_type and avs_video_frame_amend_pixel_type to C interface as well 
- Fix (#327) Histogram "color2" markers. Fix right shifted 15 degree dots, fix square for bits>8
- Feature (#317): (V10 interface) The color format of a VideoFrame can now be retrieved with its GetPixelType()
  function. Before, there was no reliable way of knowing it on a frame from propGetFrame().
  The internally stored pixel_type in VideoFrame is properly converted upon a Subframe (Y8-32), SubframePlanar (strip alpha).
- Feature (#317): (V10 interface) added ``VideoFrame::AmendPixelType`` and ``avs_video_frame_amend_pixel_type``.
  Introduced in order to keep VideoInfo and VideoFrame pixel_type synchronized for special cases:
  when filter constructor would just change ``VideoInfo::pixel_type``, but the frame would be passed w/o any change, like in ``ConvertFromDoubleWidth`` or ``CombinePlanes``.
- Feature (#314): Added AVSValue::GetType()
  Returns an AvsValueType enum directly, one can use it instead of calling all IsXXX functions to establish the type. (Rust use case)
- Enhancement (#314): (avisynth.h) Gave all enums of public C++ API a name, and added DEFAULT_PLANE to AvsPlane (also in C API).
- Fix (#314): (avisynth.h) Changed NewVideoFrameP() property source argument to const in accordance with copyFrameProps(), since it's not meant to be written
  Fixed in C interface as well: avs_new_video_frame_p and avs_new_video_frame_p_a: prop_src argument now const (no change in use)
- Enhancement (#314): Made VideoFrameBuffer destructor public like in other classes of the public API to prevent compiler errors downstream when calling non-const member functions
- "Text" new parameter: "placement" for chroma location hint
  - Used in subsampled YUV formats, otherwise ignored.
  - Valid values for "placement" are the same as in ChromaInPlacement and 
    ChromaOutPlacement in the Convert functions.
  - Meaningful values: "center", "left", "auto" at the moment
  - Default value is 
    - read from "_ChromaLocation" frame property, otherwise "left"
    - override or set from "placement" parameter if parameter is other than "auto"
    - if "auto" + have frame property -> use frame property
    - if "auto" + no frame property -> use "left"
    - no frame property and no parameter -> use "left"
  - Only "center" and "left" is implemented. (center is known as jpeg or mpeg1, left is known as mpeg2)
    If "center" is given directly or read from frame property, it will be used.
    Otherwise "Text" renders chroma as "left" (mpeg2)
- "Text": Almost fully rewritten. 
  (#310) Support any width of bdf fonts (but still of fixed width)
  Render in YUY2 is as nice as in YV16
  Halo is not limited to original character matrix boundaries
  Halo is not character based, but rendered on the displayed string as a whole.
  Some speed enhancements, mainly for subsampled formats and outlined (with halo) styles
- Enhancement (#315): Show exception message as well if a v2.6-style plugin throws AvisynthError in its
  AvisynthPluginInit3() instead of only "'xy.dll' cannot be used as a plugin for AviSynth."
- "Text": draw rightmost on-screen character even if only partially visible (was: not drawn at all)
- "Text": support more from the BDF standard (issue #310): per-character boundary boxes and shifts
- "Text" (#310): support 17-32 pixel wide external BDF fonts (issue #310)
- Fix: "Text" rounding negative x or y coordinates (e.g. x=-1 resulted in 0 instead of -1)
- Fix: "Text" would omit last character when x<0
- Fix: "Text" halo_color needs only MSB=$FF and not the exact $FF000000 constant for fade
- "Text" ``halo_color`` allows to have both halo and shaded background when halo_color MSB=$FE
- "Text" much nicer rendering of subsampled formats (#308)
- CMakeLists.txt: add support for Intel C++ Compiler 2022
- Address Issue #305: Support for non-decorated avisynth_c_plugin_init in 32 bit C-plugins
- Huge documentation update by Reel-Deal
- Fix (#304): ColorYUV analyze=true was displaying wrong min-max values for YUY2
- Fix: C API undefined behavior when upstream throw runtime error 
  (released in test2, fixed in test6 - ffdshow crash)
- Mute compilation warnings in avisynth.h
- CMakeLists.txt: fix clang-cl/intel with ninja generator
- Fix (#293): "Text" to throw proper error message if the specified font name (e.g. Arial) is not found among internal bitmap fonts.
- Fix (#293): "Subtitle" and "Text" filter to respect the explicitely given coorditanes for y=-1 or x=-1, 
  instead of applying vertical/horizontal center alignment.
- Fix: C interface crash when using avs_new_video_frame_p(_a)
- Fix (#283): broken runtime functions min/max/minmaxdifference when threshold is not 0 (returned -1). Regression in 3.7.2
- New: add a sixth array element to PlaneMinMaxStats: average. Defines variable "PlaneStats_average" as well if setting variables is required.
- Fix (#282): ConvertToRGB
  - do check for exact 8 or 16 bit input, because packed RGB formats exist only for 8 and 16 bits
  - keep alpha for RGBA planar - convert RGBAP8/16 to RGB32/64, while RGBP8/16 is still RGB24/48

20220317 3.7.2
--------------
- C interface Win32 access: fix issue by adding V8 interface function names to avisynth.def
  or else names are decorated (Issue #276) 
  e.g. DLL published _avs_get_frame_props_ro@8 instead of avs_get_frame_props_ro
- ShowRed/Green/Blue/Alpha/Y/U/V: addition to earlier fixes:
  When clips are planar and both source and destination format have alpha plane, 
  then it will be copied instead of filled with 255d.
  Additional checking is done for alpha plane size when ShowU/V, because when
  source is subsampled the original alpha plane cannot be copied (larger).
- ConvertBits: 
  Does not get frame 0 in constructor for frame properties if 'fulls' is directly specified. (magiblot)
  May make script initialization much quicker (Issue #275)
  https://github.com/AviSynth/AviSynthPlus/issues/275
- Trim, AudioTrim: bool 'cache' (default true) parameter. 
  Workaround for Issue #274, lower memory consumption but may be slower. 
  Benefits heavily depend on how trimmed clips are used later.
- Expr: scale_inputs to case insensitive and add floatUV to error message as an allowed value.
- propCopy: able to specify that the property list is negative.
    bool "exclude" = false # default: "props" is positive list
    
    propCopy(org,true,props=["_Matrix", "_ColorRange"], exclude=false) # merge only two properties
    propCopy(org,true,props=["_Matrix", "_ColorRange"], exclude=true) # merge all, except listed ones
    propCopy(org,props=["_Matrix", "_ColorRange"]) # erase all then copy only selected
    propCopy(org,props=["_Matrix", "_ColorRange"], exclude = true) # erase all, then copy all, except listed ones

- Version()
  New optional parameters 

    int length, int width, int height, string pixel_type, clip c

  Version clip defaults: 
    length=240, width = -1, height = -1 (-1: automatically sized to fit for font size 24)
    pixel_type = "RGB24"

  When 'clip' (a format template) is specified then pixel_type, length, 
  fps data, width and height are defined from it.
  If any additional 'length', 'width', 'height', 'pixel_type' parameter is given, it overrides defaults.
  When width and height is given and is <= 0 then it is treated as 'automatic'

  Covers feature request Issue #261

- BlankClip: allow 'colors' with array size more than the number of actual planes.
  If an array is larger, further values are simply ignored.
- BlankClip, AddBorders, LetterBox: no A=0 check for non-YUVA
- Fade filter family new parameters
    int 'color_yuv' 
    array of float 'colors'
  similar to BlankClip
- MergeRGB, MergeARGB
  - add MergeARGB parameter "pixel_type", similar to MergeRGB
  - accept pixel_type other than packed RGB formats, plus a special one is "rgb"
  - output format is planar rgb(a) (MergeRGB/MergeARGB) when
    - pixel_type = "rgb" or
    - pixel_type is empty and 
      - either input is planar RGB
      - either input is different from 8 or 16 bits (no packed RGB formats there)
    - pixel_type is explicitely set to a valid planar rgb constant e.g. "RGBP10"
  - Accept planar RGB clip in place of input clips and the appropriate color plane is copied from them
  - Fill alpha channel with zero when MergeRGB output pixel_type format is specified to have an alpha plane
  - frame property source is the R clip; _Matrix and _ChromaLocation are removed if R is not an RGB clip
- PropDelete: accept a non-empty array string as list of property names to remove
  Parameter is not optional, and has no name. It can be either a string (as before) or an array of strings
    propDelete("_Matrix") # old syntax, still accepted
    propDelete(["_Matrix", "_ColorRange"])
- PropCopy: new string parameter "props" as list of property names to remove
    "props": a non-empty array of strings
    
    old syntax, still accepted:
      propCopy(org,true) # merge from all org's properties
      propCopy(org,false) # erase all then copy all org's properties (exact copy)
    new syntax
      propCopy(org,true,props=["_Matrix", "_ColorRange"]) # merge
      propCopy(org,props=["_Matrix", "_ColorRange"]) # erase all then copy only selected
- Histogram Levels: stop using shades of grey on top of bars.
- Histogram Levels: use bar color 255 for RGB instead of Y's 235. (and scaled eqivivalents)
- Fix: Histogram "Levels": prevent crash when factor=0.0
- Fix: Histogram "Levels": fix regression incorrect "factor" applied for U/V part drawing when format was subsampled (non-444)
  Regression since 20160916 r2666 (commit 986e2756)
- Histogram "Audiolevels" and StereoOverlay to deny planar RGB
- Histogram "Luma": support 10-16 and 32 bits
- Histogram: give parameter name "factor" and type 'float' for Histogram's unnamed optional parameter used in "Level" mode.
  Other modes just ignore this parameter if given.
- Fix: Histogram "color" may crash on certain dimensions for subsampled formats. 
  Regression since 20180301 r2632.
- Fix: Histogram "color" and "color2" mode check and give error on Planar RGB
- Fix: missing Histogram "color2" CCIR rectangle top and bottom line (black on black) 
  Regression since 3.6.2-test1 (commit 1fc82f03)
- Fix: Compare to support 10-14 bits 
  was: factor was always using 65535 (2^16-1) instead of (2^bit depth - 1)
  was: 16 bit luma/rgb color values were used for drawing graph
- Fix: Compare
  'channels' parameter default to "Y" when input is greyscale;
  instead of "YUV" which was giving error because of U and V does not exist for this format.
- ShowRed/Green/Blue/Alpha/Y/U/V
  - support YUY2 input
  - support YV411 output
  - (not changed: ShowU/ShowV may give error for 420, 422 or 411 format outputs when clip dimensions are
    not eligible for a given output subsampling (check for appropriate mod2 or mod4 width or height)
  - Copy alpha from source when target is alpha-capable
  - Fill alpha with maximum pixel value when target is alpha-capable but source ha no alpha component
  - Delete _Matrix and _ChromaLocation frame properties when needed.
  - More consistent behaviour for YUV and planar RGB sources.
    
    Default pixel_type is adaptive. If none or empty ("") is given for pixel_type then target format is
    - YUV444 when source is Y, YUV or YUVA
    - RGB32/64 (packed RGB) when source is RGB24/32/48/64
    - RGBP (planar RGB) when source is RGBP or RGBAP

    When 'rgb' is given for pixel_type then then target format is

    - RGB32/64 (packed) when source is RGB24/32/48/64 - old, compatible way
    - RGB planar when source is planar RGB(A) or YUV(A) or Y - changed from rgb32/64 because all bit depth must be supported

    When 'yuv' is given (new option!) for pixel_type then then target format is

    - YUV444 for all sources

    Also there is a new option when pixel_type is still not exact, and is given w/o bit depth.
    pixel_type which describes the format without bit depth is automatically extended to a valid video string constant:

      y, yuv420, yuv422, yuv444, yuva420, yuva422, yuva444, rgbp, rgbap

    Examples:

      32 bit video and pixel_type 'y' will result in "Y32"
      16 bit video and pixel_type 'yuv444' will result in "YUV444P16"
      8 bit video and pixel_type 'rgbap' will result in "RGBAP8"

- Fix #263. Escaping double-quotes results in error
- Allow top_left (2) and bottom_left (4) chroma placements for 422 in colorspace conversions, they act as "left" (0, "mpeg2")
  in order not to give error with video sources which have _ChromaLocation set to other than "mpeg2"
  See https://trac.ffmpeg.org/ticket/9598#comment:5
- Fix: Expr LUT operation Access Violation on x86 + AVX2 due to an unaligned internal buffer (<32 bytes)
- Fix: Chroma full scale as ITU Rec H.273 (e.g +/-127.5 and not +/-127) in internal converters, ColorYUV and Histogram
- Fix #257: regression in 3.7.1:  GreyScale to not convert to limited range when input is RGB. Regression in 3.7.1
  Accepts only matrix names of limited range as it is put in the documentation.
- Fix #256: ColorYUV(analyse=true) to not set _ColorRange property to "full" if input has no such 
  property and range cannot be 100% sure established. In general: when no _ColorRange for input and 
  no parameter which would rely on a supposed default (such as full range for gamma), then an
  output frame property is not added.
  When no _ColorRange for input and no other parameters to hint color range then 
  - gamma<>0 sets full range
  - opt="coring" sets limited range
  - otherwise no _ColorRange for output would be set
- Overlay (#255): "blend": using accurate formula using float calculation. 8 bit basic case is slower now when opacity=1.0.
  Higher bit depths and opacity<1.0 cases are quicker.
  Mask processing suffered from inaccuracy. For speed reasons mask value 0 to 255 were handled
  as mask/256 instead of mask/255. Since with such calculation maximum value was not the expected 1.0 but rather 255/256 (0.996)
  this case was specially treated as 1.0 to give Overlay proper results at least the the two extremes.
  But for example applying mask=129 to pixel=255 resulted in result_pixel=128 instead of 129. This was valid on higher bit depths as well.
  Note 3.7.2 Test2 has a regression of broken maskless mode for 0<opacity<1 which was fixed in 3.7.2 test 3
- Fix: Attempt to resolve deadlock when an Eval'd (Prefetch inside) Clip result is 
  used in Invoke which calls a filter with GetFrame in its constructor.
  (AvsPMod use case which Invokes frame prop read / ConvertToRGB32 after having the AVS script evaluated)
  Remark: problem emerged in 3.7.1test22 which is trying to read frame properties of the 0th frame in its constructor.
  A similar deadlock situation was already fixed earlier in Neo branch and had been backported but it did not cover this use case.
  Note: Prefetch(1) case was fixed in 3.7.2 Test3

20220122 3.7.1a
---------------
(no binaries)
- Update some rst docs
- Linux: avs_core/CMakeLists: provide version.h and arch.h with installed headers
- Fix: Histogram AudioLevels half character upshift (regression since v3.6)
- Bump Copyright year to 2022

20211231 3.7.1
--------------
- Bump AVISYNTH_INTERFACE_VERSION to 9, AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION to 0
- Fix: Debug build does not crash with stack overflow when some 1000+ clips are in filter chain.
- Fix memory and speed issues when Prefetch was not the last position or there are multiple Prefetch.
  Thanks to magiblot for reporting the issue and pointing out the possible resolution https://github.com/AviSynth/AviSynthPlus/issues/244
  Phenomenon: 
  - MT_MULTI_INSTANCE filters were kept multithreaded and instantiated after the Prefetch line.
    When another Prefetch appeared later, its intended value was not set properly.
  - MT_MULTI_INSTANCE filters were instantiated in a larger count that the actual Prefetch value.
    E.g. Prefetch 3 created 4 filter instances, values 4 to 7 were resulting in 8 filter instances
    and Prefetch 8 to 15 created 16 filter instances, etc.
    When the filter was memory-allocation heavy (like DepanEstimate which allocates large fftw3 buffers in its constructor)
    it caused excession memory consumption because unnecessary filter instances were created.
    For example Prefetch(8) created 16 instances of which 8 was not even used.
  
  Fixes:
  - limit and set proper thread count for 2nd, 3rd.. or no further Prefetch
  - MT_MULTI_INSTANCE filter instances limited to N (Prefetch value) and not the next power of two N

- CombinePlanes: a bit optimized MergeLuma-like cases. (Dogway's finding)
  Theory behind: when a frame has exactly one 'user' (no other frames are yet referencing it) then it can 
  directly be grabbed and made writable without any frame plane content copying.
  When this "I'm the only one" condition is fulfilled and the below-written conditions are set then it can be a bit quicker
  then the ordinary "make a new frame and copy the referenced input frames into that" logic works.
  1.) Source clip has the same format as the target, and the first plane ID is the same.
      Y comes from first clip (no Y plane copy, the input frame containing Y is reused), U and V are copied
  2.) Second clip has the same format as the target, and the 2nd and 3rd plane ID is the same
      U and V comes from 2nd clip (no UV copy, frame containing U and V is reused), 
      while Y (or the given first plane ID) is copied from first clip. When there is a 

Example:

    Colorbars(pixel_type="YV12")
    ConvertBits(16)
    a=last # UV is kept
    Blur(1)
    #luma comes from LAST, a's UV is copied to last
    x=MergeLuma(a,last)
    y=CombinePlanes(last,a,planes="YUV",pixel_type="YUV420P16")
    y  # or x
    Prefetch(4)

  Comparison: new CombinePlanes and the usual MergeLuma showed ~4600 fps while old CombinePlanes run at only 3540 fps

- Linux: Show more information when dlopen fails
- Fix: "Text" filter would crash when y coord is odd and format has vertical subsampling
- Working on traditional rst documentation. Filter SDK, Changelog, etc.

- New array modifier function: ArraySet

  For memo here is the list of avaliable array manipulator functions
  - ArrayAdd - append
  - ArrayDel - delete at position
  - ArrayIns - insert before position
  - ArraySet - replace at position

  ArrayIns
  ^^^^^^^^

  ArrayIns(array_to_mod, value_to_insert, index1 [, index2, index3...])

      Insert a value into an array or into its subarray.
      Returns a new array with value_to_insert inserted into array_to_mod (1D array) or array_to_mod[index1 (, index2, index3...)] (multi-dimensional array)
      The indexes point to the insertion point. Index 0 will insert at the beginning of the array.
      Index (ArraySize) will insert after the last element (same as ArrayAdd - append)
      Original array (as with the other functions) remains untouched.

  ArrayAdd
  ^^^^^^^^

  ArrayAdd(array_to_mod, value_to_append [, index1, index2, index3...])

      Appends value to the end of an array or its subarray
      Returns a new array with value_to_append appended to array_to_mod (1D array) or array_to_mod[index1 (, index2, index3...)] (multi-dimensional array).
      Original array (as with the other functions) remains untouched.

  ArrayDel
  ^^^^^^^^

  ArrayDel(array_to_mod, index1 (, index2, index3...])

      Returns a new array in which the requested position was deleted.
      Original array (as with the other functions) remains untouched.

  ArraySet
  ^^^^^^^^

  ArraySet(array_to_mod, replacement_value, index1 [, index2, index3...])

      Returns a new array with array_to_mod[index1 (, index2, index3...)] = replacement_value
      Original array (as with the other functions) remains untouched.

- Array modifier functions to allow multidimensional subarray indexes

Example:

    ColorbarsHD()
    # array indexes are zero based
    a = []
    a=ArrayAdd(a,[1,2]) # [[1,2]]
    a=ArrayIns(a,3,0) # [3,[1,2]]
    a=ArrayAdd(a,"s1") # [3,[1,2],"s1"]
    a=ArrayAdd(a,"s2") # [3,[1,2],"s1","s2"]
    a=ArrayDel(a,2) # [3,[1,2],"s2"]
    a=ArraySet(a,"g",1,0) # [3,["g",2],"s2"]
    a=ArrayAdd(a,"h",1) # [3,["g",2,"h"],"s2"]
    a=ArrayAdd(a,[10,11,12],1) # append to (1) -> [3,["g",2,"h",[10,11,12]],"s2"]
    a=ArrayDel(a,1,3,0) # del from (1,3,0) -> [3,["g",2,"h",[11,12]],"s2"]
    a=ArrayAdd(a,"added") # [3,["g",2,"h",[11,12]],"s2","added"]
    a=ArrayAdd(a,["yet","another","sub"]) # [3,["g",2,"h",[11,12]],"s2","added",["yet","another","sub"]]
    x=a[0] #3
    x=a[1,0] #g
    x=a[1,2] #h
    x=a[1,3,1] #12
    x=a[3] #"added"
    x=a[4,1] #"another"
    SubTitle("x = " + String(x) + " Size=" + String(a.ArraySize()))

- Expr: allow auto scaling effect on pixels obtained from relative addressing
- ConvertBits: ordered dither: possible to dither down with more than 8 bits difference like in
    Clip16.ConvertBits(8, dither=0, dither_bits=4)
  Such conversion is made in two phases. First the clip is converted to (dither_bits+8) bits; in the above example it is 12.
  If the temporary bit depth would be odd (no 9 or 11 bit support in Avisynth+) then it is made even.
  bit depth that differs in only 8 bits for the target. Then this intermediate clip is converted to the required end target.
- Quicker ClearProperties and CopyProperties filters (by using MakePropertyWritable instead of MakeWritable).
- Fix: MinMax runtime filter family: check plane existance (e.g. error when requesting RPlaneMinMaxDifference on YV12)
- Fix: prevent x64 debug AviSynth builds from crashing in VirtualDub2 (opened through CAVIStreamSynth)
- ExtractY/U/V/R/G/B/A, PlaneToY: delete _ChromaLocation property. Set _ColorRange property to "full" if source is Alpha plane
- AviSynth interface additions: extend queryable internal environment properties.
  Since Interface version 8 IScriptEnvironment::GetEnvProperty (Avisynth.h) and avs_get_env_property (avisynth_c.h)
  interface functions can query some specific internal properties of AviSynth core. Thread count, etc..
  These are mainly for internal use but some can be useful for plugins and external applications.
  Each requested property has an identification number, they are found in avisynth.h and avisynth_c.h

  This addition brought new properties to query: host system's endianness, interface version and bugfix subversion.
  Relevant enum names start with AEP_ (cpp) or AVS_AEP_ (c) (AEP stands for Avisynth Environment Property)
  
  Details:
  
  AEP_HOST_SYSTEM_ENDIANNESS (c++) AVS_AEP_HOST_SYSTEM_ENDIANNESS (c)
    Populated by 'little', 'big', or 'middle' based on what GCC and/or Clang report at compile time.

  AEP_INTERFACE_VERSION (c++) AVS_AEP_INTERFACE_VERSION (c)
    for requesting actual interface (main) version. An long awaited function. 
    So far the actual interface version could be queried only indirectly, with trial and error, by starting from e.g. 10 then
    going back one by one until CheckVersion() did not report an exception/error code. 

    Even for V8 interface this was a bit tricky, the only way to detect was the infamous
      has_at_least_v8 = true;
      try { env->CheckVersion(8); } catch (const AvisynthError&) { has_at_least_v8 = false; }
    method.
    
    Now (starting from interface version 8.1) a direct version query is supported as well.
    Of course this (one or two direct call only) is the future.
    Programs or plugins which would like to identify older systems still must rely partially on the CheckVersion method.

    CPP interface (through avisynth.h).

      IScriptEnvironment *env = ...
      int avisynth_if_ver = 6;
      int avisynth_bugfix_ver = 0;
      try { 
        avisynth_if_ver = env->GetEnvProperty(AEP_INTERFACE_VERSION); 
        avisynth_bugfix_ver = env->GetEnvProperty(AEP_INTERFACE_BUGFIX);      
      } 
      catch (const AvisynthError&) { 
        try { env->CheckVersion(8); avisynth_if_ver = 8; } catch (const AvisynthError&) { }
      }
      has_at_least_v8 = avisynth_if_ver >= 8; // frame properties, NewVideoFrameP, other V8 environment functions
      has_at_least_v8_1 = avisynth_if_ver > 8 || (avisynth_if_ver == 8 && avisynth_bugfix_ver >= 1);
      // 8.1: C interface frameprop access fixed, IsPropertyWritable/MakePropertyWritable support, extended GetEnvProperty queries
      has_at_least_v9 = avisynth_if_ver >= 9; // future

    C interface (through avisynth_c.h)

      AVS_ScriptEnvironment *env = ...
      int avisynth_if_ver = 6; // guessed minimum
      int avisynth_bugfix_ver = 0;
      int retval = avs_check_version(env, 8);
      if (retval == 0) {
        avisynth_if_ver = 8;
        // V8 at least, we have avs_get_env_property but AVS_AEP_INTERFACE_VERSION query may not be supported
        int retval = avs_get_env_property(env, AVS_AEP_INTERFACE_VERSION);
        if(env->error == 0) {
          avisynth_if_ver = retval;
          retval = avs_get_env_property(env, AVS_AEP_INTERFACE_BUGFIX);
          if(env->error == 0)
            avisynth_bugfix_ver = retval;
        }
      }
      has_at_least_v8 = avisynth_if_ver >= 8; // frame properties, NewVideoFrameP, other V8 environment functions
      has_at_least_v8_1 = avisynth_if_ver > 8 || (avisynth_if_ver == 8 && avisynth_bugfix_ver >= 1);
      // 8.1: C interface frameprop access fixed, IsPropertyWritable/MakePropertyWritable support, extended GetEnvProperty queries
      has_at_least_v9 = avisynth_if_ver >= 9; // future
 

  AEP_INTERFACE_BUGFIX (c++) AVS_AEP_INTERFACE_BUGFIX (c)
    Denotes situations where there isn't a breaking change to the API,
    but we need to identify when a particular change, fix or addition
    to various API-adjacent bits might have occurred.  Could also be
    used when any new functions get added.

    Since the number is modelled as 'changes since API bump' and
    intended to be used in conjunction with checking the main
    AVISYNTH_INTERFACE_VERSION, whenever the main INTERFACE_VERSION
    gets raised, the value of INTERFACE_BUGFIX should be reset to zero.

    The BUGFIX version is added here with already incremented once,
    both because the addition of AVISYNTH_INTERFACE_BUGFIX_VERSION
    itself would require it, but also because it's intended to signify
    the fix to the C interface allowing frame properties to be read
    back (which was the situation that spurred this define to exist
    in the first place).

- CMake build environment:
  While we do need the compiler to support C++17 features, we can 
  get by on older GCC using CMake 3.6 and -std=c++-1z with some other fixes.
  CMAKE_CXX_STANDARD can be raised intelligently to 17 based on whether we detect CMake 3.8 or higher.
- Add AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION

- Avisynth programming interface V8.1 or V9(?)):
  Add 'MakePropertyWritable' to the IScriptEnvironment (CPP interface), avs_make_property_writable (C interface)
  Add 'VideoFrame::IsPropertyWritable' (CPP interface), avs_is_property_writable (C interface)
  (AviSynth interface version will be stepped to V9 in the release version?)

    bool env->MakePropertyWritable(PVideoFrame *);
    bool VideoFrame::IsPropertyWritable();
  
  'MakePropertyWritable' is similar to 'MakeWritable' but it does not copy all bytes of the frame content in order to have a writable property set.
  
  Reason: 'propSet' is a filter which does not alter frame content, but sets the given frame property in its each GetFrame.
  So far it used MakeWritable to obtain a safely modifiable copy of frame properties, however - as a side-effect - full copy of frame content was performed.
  (env->getFramePropsRW alone does not ensure a uniquely modifiable property set, it just obtains a pointer which can be used in the property setter functions)
  (Note: frame properties of frames obtained by NewVideoFrame, MakeWritable and SubFrame are still safe to modify)
- Expr: when actual bit depth is too large for building LUT table, fallback to realtime mode.
  lut_x 1D (realtime when 32 bit) 
  lut_xy 2D (realtime when 16 or 32 bits)
- Expr: allow 'f32' as internal autoscale target (was: i8, i10, i12, i14, i16 were accepted, only integers)
  affects: 'scale_inputs' when "int", "intf", "all", "allf"
  more on that (todo: refresh docs) http://avisynth.nl/index.php/Expr
- Expr: fix conversion factor (+correct chroma scaling) when integer-to-integer full-scale automatic range scaling was required
- New: Expr: new parameter integer 'lut'
  integer 'lut' (default 0)
    0: realtime expression
    1: expression is converted to 1D lut (lut_x)
    2: expression is converted to 2D lut (lut_xy)
   Valid bit depths: lut=1 : 8-16 bits. lut=2 : 8-14 bits. Note: a 14 bit 2D lut needs (2^14)*(2^14)*2 bytes buffer in memory per plane (~1GByte)
   In lut mode some keywords are forbidden in the expression: sx, sy, sxr, syr, frameno, time, relative pixel addressing
- New: ArrayAdd(a, b): appends b to the end of a (a is array, b any value to append)
  Example:
    a = []
    a=ArrayAdd(a,[1,2]) # [[1,2]]
    a=ArrayIns(a,3,0) # [3,[1,2]]
    a=ArrayAdd(a,"s1") # [3,[1,2],"s1"]
    a=ArrayAdd(a,"s2") # [3,[1,2],"s1","s2"]
    a=ArrayDel(a,2) # [3,[1,2],"s2"]
- New: ArrayIns(a, b, n): inserts b into a to position n (a is array, b is the value to insert, n is a zero based index. 0: inserts at the beginning, array_size: inserts after the last element)
- New: ArrayDel(a, n): removes the n-th element from a (a is array, n is a zero based index, must be a valid index between 0 and arraysize-1)
- Enhancement: xPlaneMin/Max/Median/MinMaxDifference runtime functions to accept old packed formats (RGB24/32/48/64 and YUY2)
  (By autoconverting them to Planar RGB or YV16)
- New runtime function: PlaneMinMaxStats(clip, float "threshold", int "offset", int "plane", bool "setvar")
  Returns an 5-element array with [min,max,thresholded minimum,thresholded maximum,median]
  Parameters:
    float 'threshold': a percent number between 0.0 and 100.0%
    int 'offset': if not 0, they can be used for pulling statistics from a frame number relative to the actual one
    int 'plane' (default 0): 
         0, 1, 2 or 3 
         for YUV inputs they mean Y=0,U=1,V=2,A=3 planes
         for RGB inputs R=0,G=1,B=2 and A=3 planes
    bool 'setvar' (default false): 
         when true then it writes a global variables named 
        "PlaneStats_min" "PlaneStats_max" "PlaneStats_thmin" "PlaneStats_thmax" "PlaneStats_median"

  Note: using global variables are thread safe from ScriptClip only when used with 'function'-syntax call with its default 'local'=true

  Example:

  # function-syntax ScriptClip + runtime function call + dedicated global var demo
  # Here 'local'=true (for the sake of the demo; this is the default for this mode).
  # 'local'=true makes a dedicated global variable area, in which 'last' and 'current frame'
  # A function can see only global variables. 'last' and 'current_frame' are available here - they are global variables which were
  # set by ScriptClip after creating a safe global variable stack.
  # PlaneMinMaxStats writes five global variables "PlaneStats_min", "PlaneStats_max", "PlaneStats_thmin", "PlaneStats_thmax", "PlaneStats_median"
  ScriptClip( function [] () {
    x=PlaneMinMaxStats(threshold=30, offset=0, plane=1, setvar=true)
    subtitle("min=" + string(PlaneStats_min) + " thmax" + String(PlaneStats_thmax) + " median = " + String(PlaneStats_Median) + " median_too=" + String(x[4]))
    } , local = true) 

- Language syntax: accept arrays in the place of "val" script function parameter type regardless of being named or unnamed. 
  (Note: "val" is "." in internal function signatures)
  Example:
    BlankClip(pixel_type="yv12")
    r([1, 2, 3])
    r(n=[10,11,[12,13]])
    r("hello")
    function r(clip c, val "n")
    {
      if (IsArray(n)) {
       if (IsArray(n[2])) {
         return Subtitle(c, String(n[2,1]), align=8) #13 at the top
       } else {
         return Subtitle(c, String(n[2]), align=2) #3 at the bottom
       }
      } else {
        return Subtitle(c, String(n), align=5) #hello in the center
      }
    }

- Histogram "Levels": more precise drawing when bit depth is different from histogram's resolution bit depth
- Expr: no more banker's rounding when converting back float result to integer pixels. Using the usual truncate(x+0.5) rounding method
- ColorYUV: fix 32 bit float output
- ColorYUV: More consistent and accurate output across different color spaces, match with ConvertBits fulls-fulld conversions
- ColorYUV: set _ColorRange frame property
  levels = "TV->PC" -> full
  levels = "PC->TV" or "PC->TV.Y" or "TV" -> limited
  levels = (not given) and _ColorRange property exists -> keeps _ColorRange 
  levels = (not given) and no _ColorRange property  -> full range (old default behaviour)
- ColorYUV: when no hint is given by parameter "levels" then use _ColorRange (limited/full) frame property for establishing source range 
  If _ColorRange does not exist, it treats input as full range (old default behaviour)
  Why: when there is no limited<->full conversion, but gamma is provided then this info is still used in gamma calculation.
- ColorYUV: fixes for showyuv=true:
  - fix display when bits=32
  - "showyuv_fullrange"=true case: U and V range is chroma center +/- span (1..max) for integer bit depths instead of 0..max
    Shown ranges:
    For bits=8: 128 +/- 127 (range 1..255 is shown) (UV size is 255x255 -> 510x510 image YV12)
    bits=10: range 512 +/- 511 (UV size is 1023x1023 -> 2046x2046 image YUV420P10)
    bits=12: range 2048 +/- 2047 (UV size is same as 10 bits 1023x1023 -> 2046x2046 image YUV420P12)
    bits=14: range 8192 +/- 8191 (UV size is same as 10 bits 1023x1023 -> 2046x2046 image YUV420P14)
    bits=16: range 32768 +/- 32767 (UV size is same as 10 bits 1023x1023 -> 2046x2046 image YUV420P16)
    bits=32: range 0.0 +/- 0.5 (UV size is same as 10 bits 1023x1023 -> 2046x2046 image YUV420PS)
    In general: chroma center is 2^(N-1); span is (2^(N-1))-1 where N is the bit depth
- propShow: display _Matrix, _ColorRange and _ChromaLocation constants with friendly names
- Info on Wincows XP compatibility (Microsoft side)
  Avisynth+ can be build to be XP compatible (VS2019): v141_xp toolset and -Z-threadSafeInit flag.
  But in order to work, a _compatible_ (=not latest) Visual C++ runtime is still needed (XP support has been stopped by MS meanwhile)
  As experienced here: https://github.com/AviSynth/AviSynthPlus/issues/241
  The latest XP compatible version is probably 14.28.29213.0.
  Links to official installers for last XP compatible Microsoft Visual C++ 2015-2019 Redistributable (version 14.28.29213):
  x64 - https://download.visualstudio.microsoft.com/download/pr/566435ac-4e1c-434b-b93f-aecc71e8cffc/B75590149FA14B37997C35724BC93776F67E08BFF9BD5A69FACBF41B3846D084/VC_redist.x64.exe
  x86 - https://download.visualstudio.microsoft.com/download/pr/566435ac-4e1c-434b-b93f-aecc71e8cffc/0D59EC7FDBF05DE813736BF875CEA5C894FFF4769F60E32E87BD48406BBF0A3A/VC_redist.x86.exe 

- Expr: new function "sgn". Returns -1 when x is negative; 0 if zero; 1 when x is positive
- Expr: atan2 to SSE2 and AVX2. Up to 20x speed.
  Reference: https://stackoverflow.com/questions/46210708/atan2-approximation-with-11bits-in-mantissa-on-x86with-sse2-and-armwith-vfpv4
  max relative error = 3.53486939e-5
  Its only protection that atan2(0,0) returns 0 instead on NaN.

    ColorbarsHD(pixel_type="YUV444PS")
    x=ExtractU
    y=ExtractV
    clip_C = Expr(x,y,"y x atan2", optSSE2=false) # 52 fps
    clip_SSE2 = Expr(x,y,"y x atan2", optAVX2=false) # 484 fps
    clip_AVX2 = Expr(x,y,"y x atan2") # 1000 fps
    clip_AVX2

  (Hint: in actual AvsPMod you can check actual 16 bit or even float Y-U-V values with its color-picker)
  
- Expr: add "neg": negates stack top: a = -a
- Floyd dither ("dither"=1)
  - add native fulls-fulld support, add special chroma handling when full-range = true involved
  - valid "dither_bits" parameter 1 to 16 (similar to ordered dither)
  - special handling of low (1-7 bits) "dither_bits" => result looks nice, same as at ordered dither
  - more optimized to frequently used source and dither target bits differences: 2,4,6 and 8
    (covers typical 16->8, 10->8, 16->10 bit conversions; others have ~-10% speed, less than 8 bit targets are -20-25% )
- (fix YV411 to and from conversion - regression since recent chroma placement addition)
- ConvertBits: Support YUY2 (by autoconverting to and from YV16), support YV411
- ConvertBits: "bits" parameter is not compulsory, since the dit depths can stay as it was before. One can call like ConvertBits(fulld=true)
- ConvertBits: "dither" parameter: type changed to integer. Why was it float? :) valid values were 0 and 1
- ConvertBits: source: dither almost full refactor
- ConvertBits: allow dithering down from 8 bit sources (use case: specify parameter "dither_bits" less than 8)
  Example: My8bitVideo.ConvertBits(8, fulls=true, fulld=true, dither = 0, dither_bits=1)
- ConvertBits: ordered dither (dither_type=0) new features
  - add AVX2
  - allow odd dither_bits values, 1-16 bits (was: 2,4,6,8,..). The difference is still maximum 8, so dither_bits=1 is available
    only for 8 bit sources. (memo: for Floyd (dither=1) the minimum remained 0, allowed range is 0-16)
  - correct conversion of full-range chroma at 8-16 bits, keeping center
  - fulls-fulld mix support (conversion - if any - happens before dithering)
  - when dither target bitdepth is less than 8, then special measures are taken in order to show 'nice' output;
    using dither_bits=1 would be especially ugly without this. (dither table is treated as signed float, autocorrect levels)
    Why autocorrect? Ordered dither produces (2^dither_bits) different pixel values.
    e.g. dither_bits=1 results in pixel values 0 and 1; dither_bits=2 => 0 to 3, and so on, dither_bits=7 => 0 to 127
    When these dithered pixel values are scaled back to 8 bits, Avisynth stretches the upper extremes to 255 (8 bit case).
    At dither_bits=1 instead of 0, 128 we get 0 and 255. Or at dither_bits=2 the values 0, 64, 128, 192 are translated to 0, 85, 170, 255.
    Note: for low dither targets RGB definitely looks better.

- Use _Matrix name "bt470m" for value=4 ("fcc" is still kept)
  Source: Rename AVS_MATRIX_FCC to AVS_MATRIX_BT470_M 
- ConvertBits: Correct conversion of full-range chroma at 8-16 bits, keeping center (32 bit float was O.K.) (ditherless case)
- ConvertBits: Direct, much quicker conversions between 8-16 bit formats when either source or target is full range, avx2 support (ditherless case)
               Special even quicker case: 8->16 bit fulls=true, fulld=true (simply *257)
- ConvertBits: Fix: fulls=true->fulld=true 16->8 bit missing rounding
- CMake/source: Intel C++ Compiler 2021 and Intel C++ Compiler 19.2 support
  With the help of CMake GUI:
  - Generator: "Visual Studio 16 2019"
  - Optional toolset to use (-T option): (type to the editbox)
    For LLVM based icx: Intel C++ Compiler 2021
    For classic 19.2 icl: Intel C++ Compiler 19.2
  - Specify native compilers (choose radiobutton),
    then browse for the appropriate compiler executable path. For example:
    icx: C:\Program Files (x86)\Intel\oneAPI\compiler\latest\windows\bin\icx.exe
    icl: C:\Program Files (x86)\Intel\oneAPI\compiler\latest\windows\bin\intel64\icl.exe
  There are some bugs in the Intel-VS integration: 
  If you have errors like "xilink: : error : Assertion failed (shared/driver/drvutils.c, line 312" then
  as a workaround you must copy clang.exe (by default it is located in C:\Program Files (x86)\Intel\oneAPI\compiler\latest\windows\bin)
  to the folder beside xilink (for x64 configuration it is in C:\Program Files (x86)\Intel\oneAPI\compiler\latest\windows\bin\intel64).
- CMake/source: Intel C++ Compiler 2021 and Intel C++ Compiler 19.2 support
- ConvertBits: allow dither from 32 bits to 8-16 bits (through an internal 16 bit intermediate clip)
- ConvertBits: allow different fulls fulld when converting between integer bit depths
- ConvertBits: allow 32 bit to 32 bit conversion

    ColorbarsHD()
    # another method for converting to full range
    ConvertToRGB(matrix="709:f")
    ConvertToYUV444(matrix="709:l")
    # 8 to 32 bits
    ConvertBits(32, fulls=true, fulld=false)
    ConvertBits(32, fulld=true) # fulls=false: auto from frame prop _ColorRange
    ConvertBits(8, fulld=false, dither = 1, dither_bits=1) # low dither_bits just for fun :)
    Histogram("levels")

- Expr: consume less bytes on stack. 48x Expr call in sequence caused stack overflow
- frame property support: _ChromaLocation in various filters (e.g. ConvertToYUV422)
  New location parameter values: "top", "bottom_left", "bottom", "auto"
  "ChromaInLocation" rules:
  - if source has _ChromaLocation frame property it will be used else the default is "mpeg2" ("left")
  - if parameter is "auto" or not given at all, ChromaInLocation will be set to the above mentioned default value
  - if parameter is explicitely given, it will be used
  "ChromaOutLocation" rules:
  - default is "mpeg2" ("left")
  - if parameter is "auto" or not given at all, ChromaOutLocation will be set to the above mentioned default value
  - if parameter is explicitely given, it will be used
  
  Accepted values for "ChromaInLocation" and "ChromaOutLocation" (when source/target is a chroma subsampled format)
  (full list):
  - "left" or "mpeg2"
  - "center" or "jpeg" or "mpeg1"
  - "top_left"
  - "dv"
  - "top" 
  - "bottom_left"
  - "bottom"

  _ChromaLocation constants - as seen in propShow()
  
  AVS_CHROMA_LEFT        = 0
  AVS_CHROMA_CENTER      = 1
  AVS_CHROMA_TOP_LEFT    = 2 (4:2:0 only)
  AVS_CHROMA_TOP         = 3 (4:2:0 only)
  AVS_CHROMA_BOTTOM_LEFT = 4 (4:2:0 only)
  AVS_CHROMA_BOTTOM      = 5 (4:2:0 only)
  AVS_CHROMA_DV          = 6  Special to Avisynth

  _ChromaLocation property will be cleared when the result clip is not a chroma subsampled format (4:4:4 or RGB)

- frame propery support: preliminary _Matrix and _ColorRange in various filters
 
  Summary:

  _Matrix constants - as seen in propShow()

  AVS_MATRIX_RGB            0
  AVS_MATRIX_BT709          1
  AVS_MATRIX_UNSPECIFIED    2
  AVS_MATRIX_BT470_M        4 (instead of AVS_MATRIX_FCC)
  AVS_MATRIX_BT470_BG       5 (BT601)
  AVS_MATRIX_ST170_M        6 (practically same as 5)
  AVS_MATRIX_ST240_M        7
  AVS_MATRIX_YCGCO          8 (not supported by internal converters)
  AVS_MATRIX_BT2020_NCL     9
  AVS_MATRIX_BT2020_CL      10 (same as 9)
  AVS_MATRIX_CHROMATICITY_DERIVED_NCL 12 (not supported by internal converters)
  AVS_MATRIX_CHROMATICITY_DERIVED_CL  13 (not supported by internal converters)
  AVS_MATRIX_ICTCP          14 (not supported by internal converters)

  _ColorRange constants:

  AVS_RANGE_FULL    = 0
  AVS_RANGE_LIMITED = 1

  string "matrix" parameter possible values and their mapping (used in YUV-RGB converters)

  "rgb"          AVS_MATRIX_RGB
  "709"          AVS_MATRIX_BT709
  "unspec"       AVS_MATRIX_UNSPECIFIED
  "170m"         AVS_MATRIX_ST170_M
  "240m"         AVS_MATRIX_ST240_M
  "470bg"        AVS_MATRIX_BT470_BG
  "fcc"          AVS_MATRIX_BT470_M
  "bt470m"       AVS_MATRIX_BT470_M
  "ycgco"        AVS_MATRIX_YCGCO      not supported
  "2020ncl"      AVS_MATRIX_BT2020_NCL
  "2020cl"       AVS_MATRIX_BT2020_CL  same as 2020ncl
  "chromacl"     AVS_MATRIX_CHROMATICITY_DERIVED_CL  not supported
  "chromancl"    AVS_MATRIX_CHROMATICITY_DERIVED_NCL not supported
  "ictcp"        AVS_MATRIX_ICTCP      not supported
  "601"          AVS_MATRIX_BT470_BG   compatibility alias
  "2020"         AVS_MATRIX_BT2020_NCL compatibility alias

  the above "matrix" parameters can be followed by a "full" or "f" and "limited" or "l" or "auto" marker after a ":"
  e.g. "709:f" means the same as the old "PC.709"
  When there is no limited-ness marker, or is set to "auto" then value of _ColorRange frame property is used

  old-style "matrix" parameters are kept, their name indicate the full/limited
  For memo and the similar new string
  "rec601" same as         "170m:l"
  "rec709"                 "709:l" 
  "pc.601" and "pc601"     "170m:f"
  "pc.709" and "pc709"     "709:f" 
  "average"                - kept for compatibility, really it has no standard _Matrix equivalent
  "rec2020"                "2020cl:l"
  "pc.2020" and "pc2020"   "2020cl:f"
  
- RGB<->YUV (YUY2) conversions: frame property support _Matrix and _ColorRange
  Unlike smart external plugins, in Avisynth there is a single "matrix" parameter,
  since the function names explicitely tell whether we are converting from RGB or to RGB.

  New: additional "matrix" parameter values: see table above.
  With a new syntax "170m", "240m", "bt470m" are newly available matrixes.
  New-style matrix name can be: 
    matrix name
  or
    matrix name : full_or_limited_marker
  "auto" can appear on before and after the ":" character, e.g. "auto:full" will take matrix from frame property or default
  When converting to RGB the _Matrix parameter is set to 0 ("rgb")
- ConvertBits: frame property support: _ColorRange 
  When parameter "fulls" is not specified, whether the source clip is full or limited is decided on _ColorRange frame property.
  When no property available, then RGB clips are treated as fulls=true, while YUV are fulls=false.
  If not specified, "fulld" parameter will inherit the value of the established fulls
- ColorBars: frame property support: writes _Matrix and _ColorRange. 
  RGB: _ColorRange = 1 ("limited") - ColorBars is using studio RGB values
       _Matrix = 0 ("rgb")
- ColorBarsHD: frame property support:
        _ColorRange = 1 ("limited"), _Matrix = 1 ("709")
- BlankClip: frame property support:
   RGB: _ColorRange = 0 ("full"), _Matrix = 0 ("RGB")
   YUV: _ColorRange = 1 ("limited"), _Matrix = 6 ("170m") aka old Rec601

- Fix: Planar RGB 32 bit -> YUV matrix="PC.709"/"PC.601"/"PC.2020" resulted in greyscale image
- New function: propCopy(clip, clip [,bool 'merge'])
  Copies the frame properties of the second clip to the first.
  Parameter 'merge' (default false):
    when false: exact copy (original target properties will be lost)
    when true: keeps original properties, appends all parameters from source but overwrite if a parameter with the same name already exists.
- xxxPlaneMin xxxPlaneMax, xxxPlaneMinMaxDifference:
  - 32 bit float formats: when threshold is 0 then return real values instead of 0..1 (chroma -0.5..0.5) clamped histogram-based result
  - for threshold 0 they also became a bit quicker for 8-16 bit formats (~10% on i7-7700)
- Allow propGetXXX property getter functions called as normal functions, outside runtime
  By default frame property values are read from frame#0 which index can be overridden by the offset parameter

  Example:
    Colorbars()
    PropSet(last, "hello", 1) # Set to 1 for all frames
    # Override to 2 with runtime function except for frameNo=1
    ScriptClip("""if(current_frame!=1) {propSet("hello",2)}""")
    n0 = propGetInt("hello") # same as propGetInt("hello",offset=0)
    # or get the frame property from the Nth frame
    n1 = propGetInt("hello",offset=1)
    n2 = propGetInt("hello",offset=2)
    # n0 and n2 is 2 (overridden in runtime)
    # n1 will be 1 (keeps global setting)
    SubTitle("n0/n1/n2=" + "{n0}/{n1}/{n2}".Format)

- Add parameter string "ChromaOutPlacement" in ConvertToYV16 and ConvertToYUV422 similar to YV12/420 conversions
  4:2:2 conversions now allow ChromaInPlacement and ChromaOutPlacement parameters
  "left" ("mpeg2") and "center" ("mpeg1", "jpeg").
  Note 1: "top_left" and "dv" is still valid only for 4:2:0
  Note 2: "mpeg2" (sale as "left") was so far the default for 4:2:0 and 4:2:2 sources as well.
- Source code: use common YUV-RGB conversion matrix values and generation throughout the project
  Was: constants and calculations and inline code here and there.
  New: YUY2 RGB conversions now allow matrix "PC.2020" and "Rec2020" (as a side effect)
- 4:2:0 conversions: ChromaInPlacement and ChromaOutPlacement parameters: (see http://avisynth.nl/index.php/Convert)
  add "top_left" (new)
  add "center" and "jpeg" (as an alternative to "mpeg1"), "left" (as an alternative to "mpeg2")
- Expr: sin and cos SIMD acceleration (SSE2 and AVX2) port from VapourSynth (Akarin et al.)
- SelectRangeEvery: experimental fix on getting audio part (TomArrow; https://github.com/AviSynth/AviSynthPlus/issues/232)
- Expr: implement atan2(y,x). "yvalue xvalue atan2"
  Similarly to other trigonometric functions, function is C-only at the moment, SIMD acceleration is disabled when used in an expression.
  Returns values in the range -PI .. +PI (see C++ std::atan2 rules)
- Expr: allow x.framePropName syntax (Akarin's idea)
  Where x is the usual clip identifier letter, and after the . is the name of the frame property.
  Nonexistent or non-number frame properties return with 0.0 value
  Example (increasing brightness until frame nunmber 255)
    ColorbarsHD()
    ScriptClip("""propset("medi", current_frame)""")
    expr("x.medi","","")

- More checks on array parameters in user defined functions.
  Array-typed parameters with "name" have the value "Undefined" when they are not passed.
  Note: but the value is defined and is a zero-sized array if the parameter is unnamed, like in other Avisynth functions.

  Warning for resolving parameter handling for array of anything parameter when array(s) would be passed directly.
  Memo:
  - Avisynth signature: .+/.*
  - Script function specifier val_array or val_array_nz

  When parameter signature is array of anything (.+/.*) and the
  parameter is passed unnamed (even if it is a named parameter) then
  there is an ambiguos situation.
  Example:
    1,2,3 will be detected as [1,2,3] (compatibility)
    1 will be detected as [1] (compatibility)
    (nothing) will be detected as [], but marked in order to override it later directly by name
  Following the rule:
    Passing there a direct script array [1,2,3] will be detected as [[1,2,3]], because unnamed and untyped parameters are
    put together into an array, which has the size of the list. This is a list of 1 element which happens to be an array.
    Avisynth cannot 'guess' whether we want to define a single array directly or this array is the only one part of the list.
    [1,2,3] or [ [1,2,3] ]
  Syntax hint:
    When someone would like to pass a directly specified array (e.g. [1,2,3] instead of 1,2,3) to a .+ or .* parameter
    the parameter must be passed by name!
    Because of the existing avisynth syntax rule: arguments given as unnamed in the place of an array-of-anything parameter
    are considered to be list elements from which Avisynth creates an array

    function foo(val_array "n")
      Call                          n
      foo()                   O.K.  Undefined
      foo(1)                  O.K.  [1] (compatible Avisynth way)
      foo(1,2,3)              O.K.  [1,2,3] (compatible Avisynth way)
      foo([1,2,3])            !     [[1,2,3]] (compatible Avisynth way)
      foo([1,2,3],[4,5])      !     [[1,2,3],[4,5]] (compatible Avisynth way)
      foo(n=[1,2,3])          O.K.  [1,2,3]
      foo(n=[[1,2,3],[4,5]])  O.K.  [[1,2,3],[4,5]]
      foo(n=[])               O.K.  []
      foo(n="hello")          Syntax error, "hello" is not an array

      // unnamed signature
    function foo(val_array n)
      Call                          n
      foo()                   O.K.  [] (defined and array size is zero) Avisynth compatible behaviour

- New: script functions now supports avisynth function array signature '+' (one or more) with _nz type suffix.
  Previously only '*' style (zero or more) was supported by the original naming.
  E.g.: val_array -> .* val_array_nz -> .+, int_array -> i* int_array_nz -> i+
  Others: bool_array_nz, float_array_nz, string_array_nz, clip_array_nz, func_array_nz.
- Fix: Overlay "blend" 10+ bit clips and "opacity"<1 would leave rightmost non-mod8 (10-16 bit format) or non-mod4 (32 bit format) pixels unprocessed.
- Fix: Overlay "blend" with exactly 16 bit clips and "opacity"<1 would treat large mask values as zero (when proc>=SSE4.1)
- Parser: proper error message when a script array is passed to a non-array named function argument
  (e.g. foo(sigma=[1.1,1.1]) to [foo]f parameter signature)
- Expr: allow arbitrary variable names (instead of single letters A..Z), up to 256 different one. 
  Do not use existing keywords.
  Variable names must start with '_' or alpha, continued with '_' or alphanumeric characters.
- Expr: add 'round', 'floor', 'ceil', 'trunc' operators (nearest integer, round down, round up, round to zero)
  Acceleration requires at least SSE4.1 capable processor or else the whole expression is running in C mode.
- Fix: Expr: wrong constant folding optimization when ternary operator and Store-Only (like M^) operator is used together.
  For the expression "sxr 0.5 < 128 192 M^ 255 ?" the expected result must be the same as for "sxr 0.5 < 128 255 ?"
  Since 192 M^ is no-op regarding the expression parts.
- Recognize \' and \b and \v in escaped (e"somethg") string literals (see http://avisynth.nl/index.php/The_full_AviSynth_grammar#Literals)
- Expr: allow TAB, CR and LF characters as whitespace in expression strings
- Enable propSet to accept Clips from function type input, add propSetClip for direct parameter
  Enable propGet to return Clip, add propGetClip for direct parameter
  Clip content support for propGetAsArray propSetArray and propGetAll
- Add "PC.2020" to YUV-RGB conversion matrix set
- ColorBarsHD: use BT.709-2 for +I (Pattern 2), not BT.601
  These are from the SMPTE RP 219-1:2014, but those are also on Wikipedia now: https://en.wikipedia.org/wiki/SMPTE_color_bars
  Former values used BT.601 matrix coeff., which is wrong.
  Also fixed Pattern 1 Green.Y to conform to SMPTE RP 219-1:2014 (133, not 134).
  ColorBars: fixed studio RGB values for -I and +Q for rgb pixel types
- Speedup: Overlay mode "multiply": overlay clip is not converted to 4:4:4 internally when 420 or 422 subsampled format 
  (since only Y is used from that clip)
- Speedup: Overlay mode "multiply": SSE4.1 and AVX2 code (was: C only)
  Proper rounding in internal calculations

  SSE4.1: ~1.2-2.5X speed, AVX2: ~2-3.5X speed (i7700 x64 single thread, depending on opacity full/not, mask clip yes/no)
  # results for opacity:0.2 8/16 bit opacity:1.0 8/16 bit
  Overlay(last, ovr, mask=mask, mode = "multiply", opacity = 0.2 /*or 1.0*/)
  # 962/562/952/571 # new C
  # 934/490/1080/596 # old c
  # 1700/1370/1770/1350 # SSE4.1
  # 3050/1850/3111/1876 # AVX2

  # with no mask
  Overlay(last, ovr, mode = "multiply", opacity = 0.2 /*or 1.0*/)
  # 1330/800/2000/830 # new C
  # 1200/830/2030/1200 # old C
  # 2400/2055/2400/2060 # SSE4.1
  # 3900/3000/4100/3220 # AVX2

- Fix: ConvertAudio integer 32-to-8 bits C code garbage (regression in 3.7)
- ConvertAudio: Add direct Float from/to 8/16 conversions (C,SSE2,AVX2)
- Fix: ConvertAudio: float to 32 bit integer conversion max value glitch (regression in 3.7)
- Fix: Crash in ColorBars very first frame when followed by ResampleAudio
  Colorbars did not tolerate negative audio sample index requests which can happen at the very first frame of ResampleAudio.
- Fix: frame property access from C interface
  Unfortunately you cannot access frame properties with version <= 3.7, it will crash in those releases.

  Test sequence:
  
  AVS_VideoFrame* AVSC_CC demoCfilter_get_frame(AVS_FilterInfo* p, int n)
  {
    AVS_VideoFrame* src = avs_get_frame(p->child, n);

    avs_make_writable(p->env, &src);

    // src is an AVS_VideoFrame* 
    AVS_Map* avsmap;
    avsmap = avs_get_frame_props_rw(p->env, src);
    int error; // needed for error report, for now we'll ignore it
    // read existing propery. For test, we set it by to 77 by propSet("TestIntKey", 77) in Avisynth script
    int64_t testvalue = avs_prop_get_int(p->env, avsmap, "TestIntKey", 0, &error);

    // set new frame properties (by using the just-read integer property)
    avs_prop_set_int(p->env, avsmap, "TestIntKey2", testvalue * 2, AVS_PROPAPPENDMODE_REPLACE);
    avs_prop_set_float(p->env, avsmap, "TestFloatKey2", (testvalue * 2.0f), AVS_PROPAPPENDMODE_REPLACE);
    // store string (in general: any data), by specifying length = -1 we'll notify set_data to have strlen for getting its real size
    avs_prop_set_data(p->env, avsmap, "TestStringKey2", "testStringvalue", -1, AVS_PROPAPPENDMODE_REPLACE);

    // array test (double). Note: we can have double here, contrary to the fact that Avisynth scripts can handle only floats.
    const double test_d_array[] = { 0.5, 1.1 };
    avs_prop_set_float_array(p->env, avsmap, "TestFloatArray", test_d_array, 2);

    // array test (integer). Note: we can have int64 here, contrary to the fact that Avisynth scripts can handle only 32 bit integers.
    const int64_t test_i_array[] = { -1, 0, 1 };
    avs_prop_set_int_array(p->env, avsmap, "TestIntArray", test_i_array, 3);

    // read back the array size of a property (single properties are an 1-element arrays)
    int numElementsOfIntArray = avs_prop_num_elements(p->env, avsmap, "TestIntArray");
    avs_prop_set_int(p->env, avsmap, "TestNumElementsOfIntArray", numElementsOfIntArray, AVS_PROPAPPENDMODE_REPLACE);

    // Int property array: read back one-by-one, mul by 2, and put into another array
    int64_t test_i_array_clone[3];
    for (auto i = 0; i < numElementsOfIntArray; i++) {
      test_i_array_clone[i] = avs_prop_get_int(p->env, avsmap, "TestIntArray", i, &error) * 2;
    }
    avs_prop_set_int_array(p->env, avsmap, "TestIntArrayCloneMul2", test_i_array_clone, 3);
    
    // double property array read back as a whole, div by 3, and put into another array
    int numElementsOfFloatArray = avs_prop_num_elements(p->env, avsmap, "TestFloatArray");
    const double * tmpdarray = avs_prop_get_float_array(p->env, avsmap, "TestFloatArray", &error);
    for (auto i = 0; i < numElementsOfFloatArray; i++) {
      double tmp_d = tmpdarray[i] / 3.0;
      // first element: replace frameprop data, next ones: append new element one by one
      avs_prop_set_float(p->env, avsmap, "TestFloatArrayCloneDiv3", tmp_d, i == 0 ? AVS_PROPAPPENDMODE_REPLACE : AVS_PROPAPPENDMODE_APPEND);
    }

    // delete the key, we defined in Avisynth script
    avs_prop_delete_key(p->env, avsmap, "TestIntKey");

    // count all keys (frame property count) and put it into another frame property
    int numOfKeys = avs_prop_num_keys(p->env, avsmap);
    avs_prop_set_int(p->env, avsmap, "TestNumKeysWithoutThisOne", numOfKeys, AVS_PROPAPPENDMODE_REPLACE);

    return src;

  }


- Fix: StackVertical and packed RGB formats: get audio and parity from the first and not the last clip
- RGBAdjust: analyse=true 32 bit float support
- experimental! Fix CUDA support on specific builds (apply lost-during-merge differences from Nekopanda branch), add CMake support for the option.
- Fixes for building the core as a static library
- RGBAdjust: analyse=true 32 bit float support
- experimental! Fix CUDA support on specific builds (apply lost-during-merge differences from Nekopanda branch), add CMake support for the option.
- Fixes for building the core as a static library

20210111 3.7.0
--------------
- Haiku support
- PowerPC support
- Support for building the core as a static library (mcmtroffaes)
- Fixes for MinGW-w64 compilation
- Shibatch, TimeStretch, and ImageSeq GCC build support
- Shibatch, TimeStretch, and ImageSeq non-Windows support

20201214 3.6.2-WIP
- Fix: AddBorders did not pass frame properties

20201211 3.6.2-test7
--------------------
- Fix: propSet, propDelete and propClearAll not to ruin visibility of variables
  (property read functions are still kept being runtime only)

20201210 3.6.2-test6
-----------------------
- AviSource: fix test5 regression which refused handling old formats like YV24

20201208 3.6.2-test5
-----------------------
- Resizers: throw error on too small dimensions vs. taps
- Add ShowCRC32 debug filter. Parameters are the same as in ShowFrameNumber
- Overlay: allow 4:1:1 input
- Overlay: fix crash when mask is YUV411 and greymask=false
- Overlay: may work quicker, most input/overlay/mask/output clip format conversions moved to filter constructor
- RemoveAlphaPlane: do nothing on YUY2 instead of throwing an error message
- AviSource: support non-printing characters in fourCC code: allow [number] style, e.g. G3[0][16]
- AviSource: add Y410 (YUVA444P10) format support. Allow 'Y410' pixel_type hints.
- AviSource: decode b64a, b48r, v210, P210, P010, P016, P216, v410, Y416, r210, R10k, v308, v408, Y410 fourCCs natively.
- Fix: Average...: check for valid colorspace (e.g. no AverageB for a YUV clip)
- Add: AverageA
- New: Average...: allow YUY2, RGB24/32/48/64 inputs

20201112 3.6.2-test4
--------------------
- Fix: Overlay: Actual frame of a mask clip would be freed up too early in MT environment
- Fix: ConvertBits to ignore dither parameter instead of throwing error, in a 8 to 8 bit case

20201020 3.6.2-test3
--------------------
- Fix: GeneralConvolution missing internal rounding on 8-16 bit formats

20200831 3.6.2-test2
--------------------
- support for Win10 long file path option
- project: Improve inclusion of the ghc filesystem helper library
- project: Add a GitHub action workflow
- posix: fix crash when autoloading imports
- internally refactored ConvertAudio
- ConvertBits(8): fix dither=1 (floyd) for RGB48/RGB64
- Fix: Blur right side garbage: 16 bit+AVX2+non mod32 width
- Fix: check fn signature with implicite "last" first (3.6 regression)
- Fix: function parameters provided as arrays (e.g. GrunT callback of WriteFileIf)

20200624 3.6.2-test1
------------------
- Fix: ConvertBits (YUV): proper rounding when bit depth is reduced and origin is 10-16 bits
  (added rounder before bit-shift)
- New: Histogram("color2") to support 10+ bits.
  Allow bits=x (x=8,9,10,11,12) parameter for this kind of histogram as well.

20200619 3.6.1
--------------

Use the installer or copy files directly
- 64 bit OS:
  copy Avisynth.dll from x86 folder to the windows SysWOW64 folder
  copy Avisynth.dll from x64 folder to the windows System32 folder
- 32 bit OS
  copy Avisynth.dll from x86 folder to the windows System32 folder
- All OS: Copy appropriate files from the plugins+/plugins64+ to the appropriate Avisynth+ folder

Useful links:
-------------
Source (from 3.4): https://github.com/AviSynth/AviSynthPlus
Source (before 3.4): https://github.com/pinterf/AviSynthPlus/tree/MT
Forum: https://forum.doom9.org/showthread.php?t=168856
Forum on some avs+ filters: https://forum.doom9.org/showthread.php?t=169832
Avisynth+ info page: http://avisynth.nl/index.php/AviSynth%2B
Info on Avisynth+ new color spaces: https://forum.doom9.org/showthread.php?p=1783714#post1783714
Avisynth Universal Installer by Groucho2004: https://forum.doom9.org/showthread.php?t=172124

Short info for plugin writers
-----------------------------
  Avisynth+ header (and helper headers) are available here, or choose SDK during install:
  https://github.com/AviSynth/AviSynthPlus/tree/master/avs_core/include

  Use these headers for building x86/x64 plugins, and to use Avisynth+'s high-bitdepth related VideoInfo functions
  without any concern. When a VideoInfo function is non-existant on a system that uses your plugin,
  it won't crash, just fall back to a default behaviour. E.g. VideoInfo.BitsPerComponent() will always return 8
  when your plugin calls it on a Classic Avisynth, or pre-high bit depth Avisynth+ host.

(see readme_history.txt for details, syntax element, etc. They also appear on avisynth.nl)

20200619 3.6.1
--------------
(summary of test versions since 3.6.0)

- Fix: proper handling of autoload directories precedence:
    PluginDir+ in Software/Avisynth in HKEY_CURRENT_USER (highest priority)
    PluginDir+ in Software/Avisynth in HKEY_LOCAL_MACHINE
    PluginDir2_5 in Software/Avisynth in HKEY_CURRENT_USER
    PluginDir2_5 in Software/Avisynth in HKEY_LOCAL_MACHINE (lowest priority)
  Plugin (dll file name) found in a lower priority folder will not load if a similarly named plugin 
  already existed earlier.
- fix: GeneralConvolution: incorrect parse of negative integer coefficient (added +1)
  Regression since r2772.
- Fix: GeneralConvolution: possible crash when chroma=true for 420 and 422 formats
- Fix: ScriptClip + Runtime function object (which are new in 3.6) under heavy multithreading
- New: Histogram("levels") to allow greyscale
- Fix 3.6 regressions
  - when explicit "return last" was needed when followed by legacy function definition.
  - Windows XP is supported again (thread local storage workaround)
  - Stabilize CPP 2.5 plugins
  - allow forced named arrays usage again from plugins (MP_PipeLine)
- Frame property related constants to match existing enum style in avisynth.h.
  Plus they are not colliding now with VapourSynth's definitions.


20200607 3.6.1-test8
--------------------
- fix: GeneralConvolution: incorrect parse of negative integer coefficient (+1)
  regression since r2772
- fix: GeneralConvolution: possible crash when chroma=true for 420 and 422 formats
- Frame property related constant to match existing enum style in avisynth.h

20200605 3.6.1-test7 (internal)
- pass V3 (2.5) IScriptEnvironment for CPP plugins which directly load avisynth.dll and
  request CreateScriptEnvironment with version <= 3 

20200604 3.6.1-test6
- Fix a 3.6 regression when explicit "return last" was needed when followed by legacy function definition.
- Further Cpp 2.5 plugin compatibility fix: when a v2.5 filter is calling GetFrame from its constructor
  (hdragc)

20200603 3.6.1-test5
- Histogram("levels") to allow greyscale
- Fix 3.6 regression: CPP 2.5 interface runtime functions
- Fix 3.6 regression: forced named arrays usage from plugins (MP_PipeLine)

20200531 3.6.1-test4
- Avisynth CPP 2.5 plugin compatibility patch.
- Windows XP patch (thread local storage workaround)
- Fix: proper handling of autoload directories precedence:
    PluginDir+ in Software/Avisynth in HKEY_CURRENT_USER (highest priority)
    PluginDir+ in Software/Avisynth in HKEY_LOCAL_MACHINE
    PluginDir2_5 in Software/Avisynth in HKEY_CURRENT_USER
    PluginDir2_5 in Software/Avisynth in HKEY_LOCAL_MACHINE (lowest priority)
  Plugin (dll file name) found in a lower priority folder will not load if a similarly named plugin already existed earlier.
- Fix: ScriptClip + Runtime function object crash under multithreading
  e.g. script was crashing with high confidence:
    ColorBars(width=640, height=480, pixel_type="yv12")
    ScriptClip(function[](clip c) { propSetInt("s",function[](clip c) { return current_frame }) })
    Prefetch(100)

20200520 3.6.0
--------------
- Added predefined macros for ARM processors. Tested on Raspberry Pi 4B with the aarch64 image of Ubuntu 20.04.
- Added support for disabling the Intel SIMD intrinsics. Gets automatically disabled on non-x86 targets.
- Added submodule to allow macOS 10.13 and 10.14 to build AviSynth+ with the native Clang compiler
- Fixed some warnings on GCC (wangqr)
- Implemented GetNumPhysicalCPUs on Linux and macOS (wangqr)
- Scripts arrays (Info for plugin writers)
  Plugin parameter definition: allow type+'.' and type+'*' syntax for named array parameters

  Example:
    BlankClip has a named "colors" parameter which accepts one or more "float".
    Definition in function signature:
      [colors]f+
    Usage on the caller side: pass [235.0, 128, 128].
    Checking the proper array size is the plugin's task.

  Note:
    Plugins with named array parameter definition syntax will not work for non-array-aware AviSynth versions.

  Note2:
    Type-free unnamed arrays ".+" or ".*" cannot be followed by additional parameters

  Note3:
    A backward compatible way (AVS 2.6 and non-script-array AviSynth+ versions) of using named or unnamed arrays is to specify a single type as "." and
    the plugin would check the argument type for IsArray

- User defined functions:
  Add array parameter types:

  "array" or "val_array": array of any type.
    When unnamed, then this kind of parameter must be the very last one.
    Unnamed free-typed parametes cannot be followed by any other parameter.
    Translates to ".*" in a plugin parameter definition rule.

  "bool_array" "int_array", "float_array", "string_array", "clip_array", "func_array"
    Translates to "b*", "i*", "f*", "s*", "c*", "f*" in a plugin parameter definition rule.

  Example:

    '''
    a = [1.0, 2.0, 4.2]
    b = [3, 4, 5]
    multi = [a,b]

    sum = Summa(multi[0], multi[1], 2)
    SubTitle(Format({sum}))

    Function Summa(array "x", array "y", int "N")
    {
      sum = 0.0
      FOR(i=0,N-1) {
        sum = sum + x[i] * y[i]
      }
      return sum
    }

    or

    Function Summa(float_array x, float_array y, int "N")
    {
      sum = 0.0
      FOR(i=0,N-1) {
        sum = sum + x[i] * y[i]
      }
      return sum
    }
    '''

- IScriptEnvironment new additions
  Ex-IScriptEnvironment2: no-throw version of Invoke name change to -> InvokeTry
  Ex-INeo Invoke versions to -> Invoke2Try, Invoke3, Invoke3Try
  New (was not implemented in any former Interface): Invoke2 (Exception Thrower version of Invoke2Try)

- Test build published on (20200428)

20200428 3.6.0
--------------
- New: Format function

  Syntax:
    string Format(string format, [value1, value2, ...])

  Parameters
    - string format
      unnamed parameter, the format string
    - zero or more values for format replacement
      Single values are converted to string like in AviSynth String() function.
      If a value is a two dimensional array (only with AviSynth+ arrays enabled) then it can be
      used by a named lookup in the format expression.

  Returns
    formatted string

  Description:

    The format string consists of

        ordinary characters (except { and }), which are copied unchanged to the output,
        escape sequences {{ and }}, which are replaced with { and } respectively in the output, and
        replacement fields.

    Each replacement field has the following format:

        introductory { character;

        (optional)
        arg-id, a non-negative number;
        or:
        identifier which is used for lookup named parameters. (["name", value] construction)
        or:
        valid AviSynth variable name

        final } character.

    If arg-id is a number it specifies the index of the argument in args whose value is to be used for formatting;
    Index is zero based.

    If arg-id is string then it serves as a lookup key from the parameters list given as an array ["name",value] pair.
    If not found, then arg-id is searched among Avisynth variables.

    If arg-id is omitted, the arguments are used in order.
    Mixing manual and automatic indexing is not an error.

    Notes

    It is not an error to provide more arguments than the format string requires:

    Format("{} {}!", "Hello", "world", "something"); // OK, produces "Hello world!"

  Examples:
    By Avisynth variable
      max_pixel_value = 255
      SubTitle(Format("max={max_pixel_value}!"))

    By index:
      SubTitle(Format("{0} {1} {0}", "Home", "sweet"))

    In order:
      SubTitle(Format("{} {} {}", "AviSynth", "+", 2020))

    Array name-value pairs
      SubTitle(Format("maximum={max} minimum={min} max again {max}!", ["max",255], ["min",0]))

- frame properties framework, IScriptEnvironment extension
  - Core and concept ported from VapourSynth - thank you
  - Frame properties are really per-frame data which can only be read and written within runtime functions.
    Source filters can feed into frame properties useful data such as information on colorimetry.
  - frame properties are key-value(s) pairs
    - Key is an alphanumeric identifier.
    - Values can be of single value or array of type
      - 64 bit integers (32 bit integer when converted to AVSValue inside Avisynth+, AVSValue limitation)
      - 64 bit doubles (32 bit float when converted to AVSValue inside Avisynth+, AVSValue limitation)
      - strings (or data) with given length. strings are null terminated
      - frame references (PVideoFrame)
      - clip references (PClip)
    - property setting has 3 modes: 0-replace 1-append 2-touch (see AVSPropAppendMode in avisynth.h)
      0 - single value for that key is replaced
      1 - property is appended (make arrays by calling with mode=1 consecutively)
      2 - touch
  - from plugin writer's point of view:
    - new field in internal VideoFrame struct:
      properties, type is AVSMap* which is basically a reference counting struct for holding array of variants
    - frame property passing along the filter chain
      If your filter is not an in-place one (works with NewVideoFrame instead of MakeWritable) then
      you have to pass properties programatically by using a new version of env->NewVideoFrame: NewVideoFrameP.
      This alternative version of NewVideoFrame has a second PVideoFrame* parameter from which properties will be
      copied upon creating an empty VideoFrame.

      Unfortunately if even one filter in the chain is not passing frame properties then it is a dead end on the info.

      Whether you can (should) use it or not, the Avisynth interface version will tell you. (e.g. >= 8) which should be
      queried (best place: filter constructor)
      Unless you drop support for older avs+ or classic Avisynth 2.6, there will be a transient time when you have to support both world.
      Example:
        Check it:
          has_at_least_v8 = true;
          try { env->CheckVersion(8); } catch (const AvisynthError&) { has_at_least_v8 = false; }
        and use it:
          if (has_at_least_v8) dst = env->NewVideoFrameP(vi, &src); else dst = env->NewVideoFrame(vi);

      Another approach VideoFrame is created as before and later 'copyFrameProps' is used.

    - support functions
    In C interface:
      use avs_new_video_frame_p instead of avs_new_video_frame
      use avs_new_video_frame_p_a instead of avs_new_video_frame_a

      AVS_VideoFrame * AVSC_CC avs_new_video_frame_p(AVS_ScriptEnvironment * p, const AVS_VideoInfo * vi, AVS_VideoFrame * propSrc)
      AVS_VideoFrame * AVSC_CC avs_new_video_frame_p_a(AVS_ScriptEnvironment * p, const AVS_VideoInfo * vi, AVS_VideoFrame *propSrc, int align)

    In avisynth.h:
      enums AVSPropTypes, AVSGetPropErrors and AVSPropAppendMode
      AVSMap* is just a pointer which holds the actual list and values of frame properties.
      You don't need to know what's inside. Access its content through IScriptEnvironment or C interface calls

  - IScriptEnvironment interface is extended! For the first time since classic Avisynth 2.6 moved to IF version 6.
    AVISYNTH_INTERFACE_VERION supporting frame properties is: 8.

    [CPP interface]
    - Summary:
      New: frame propery support with NewVideoFrameP and property getter/setter/info helpers
      Old-New: moved from IScriptEnvironment2:
        GetEnvProperty (note: this is for system properties)
        Allocate, Free (buffer pools)
        GetVar versions distinctly named: GetVarTry, GetVarBool, GetVarInt, GetVarDouble, GetVarString, GetVarLong
      Old-New: moved from IScriptEnvironment2 and INeoEnv
        InvokeTry, Invoke2, Invoke2Try, Invoke3, Invoke3Try
        The "xxxTry" versions are returning bool instead of throwing NotFound if specified function does not exist

        IScriptEnvironment V6 contained only:
          AVSValue Invoke(const char* name, const AVSValue args, const char* const* arg_names = 0)
        New content, different parameter list, non-exception thrower versions
          These versions of Invoke will throw NotFound() exception like "Invoke" does
            AVSValue Invoke2(const AVSValue& implicit_last, const char* name, const AVSValue args, const char* const* arg_names = 0)
            AVSValue Invoke3(const AVSValue& implicit_last, const PFunction& func, const AVSValue args, const char* const* arg_names = 0)
          These versions of Invoke will return false instead of throwing NotFound().
            bool InvokeTry(AVSValue* result, const char* name, const AVSValue& args, const char* const* arg_names = 0)
            bool Invoke2Try(AVSValue* result, const AVSValue& implicit_last, const char* name, const AVSValue args, const char* const* arg_names = 0)
            bool Invoke3Try(AVSValue* result, const AVSValue& implicit_last, const PFunction& func, const AVSValue args, const char* const* arg_names = 0)

    - NewVideoFrame with frame property source:
        PVideoFrame NewVideoFrameP(const VideoInfo& vi, PVideoFrame* propSrc, int align = FRAME_ALIGN);

      Instead of using
        PVideoFrame src = child->GetFrame(n, env);
        PVideoFrame frame = env->NewVideoFrame(vi)

      create new video frame with passing properties by giving a source video frame
        PVideoFrame src = child->GetFrame(n, env);
        PVideoFrame dst = env->NewVideoFrameP(vi, &src);

      All core functions in Avisynth support passing frame properties as a first step.
      (Second and further steps for Avisynth core: use "standardized" frame properties for color matrix and primaries info,
      for field based flag, etc...)

      Note: MakeWritable preserves frame properties

    - copy frame properties from one frame to another: copyFrameProps
    - get property pointer for readonly access: getFramePropsRO
    - get property pointer for read/write access: getFramePropsRW
    - property count helper functions
    - clear of individual properties by key or clear everything
    - property getter and setter functions (by key, key+index, by index). Indexes are starting with 0.
    - examples in conditional.cpp, conditional_functions.cpp

      void copyFrameProps(const PVideoFrame& src, PVideoFrame& dst);
        copies frame properties from source to destination frame

      const AVSMap* getFramePropsRO(const PVideoFrame& frame);
      AVSMap* getFramePropsRW(PVideoFrame& frame);
        get pointer to the property struct for readonly or read/write purposes.
        A single frame can have one set of frame properties, but the set can be shared by multiple frames.

      int propNumKeys(const AVSMap* map);
        returns the number of frame properties for a given AVSMap. Each entry have a unique alphanumeric key.
        Key is the identifier name of the frame property.

      const char* propGetKey(const AVSMap* map, int index);
        Retrieves the key (property identifier / property name) by index. 0 <= index < propNumKeys

      int propDeleteKey(AVSMap* map, const char* key);
        Delete an entry. Returns 0 if O.K.

      int propNumElements(const AVSMap* map, const char* key);
        Queries the internal counter for a given property. Properties can be arrays,
        returned value means the array size. Non array properties return 1.
        Returns -1 if property does not exists.

      char propGetType(const AVSMap* map, const char* key);
        returns the data type.
        Type Enums are avaliable here:
          avisynth.h CPP interface:
            '''
            typedef enum AVSPropTypes {
              ptUnset = 'u',
              ptInt = 'i',
              ptFloat = 'f',
              ptData = 's',
              ptClip = 'c',
              ptFrame = 'v',
            } AVSPropTypes;
            '''
          avisynth_c.h C interface:
            '''
            enum {
              AVS_PROPTYPE_UNSET = 'u',
              AVS_PROPTYPE_INT = 'i',
              AVS_PROPTYPE_FLOAT = 'f',
              AVS_PROPTYPE_DATA = 's',
              AVS_PROPTYPE_CLIP = 'c',
              AVS_PROPTYPE_FRAME = 'v'
            };
            '''

      int64_t propGetInt(const AVSMap* map, const char* key, int index, int* error);
      double propGetFloat(const AVSMap* map, const char* key, int index, int* error);
      const char* propGetData(const AVSMap* map, const char* key, int index, int* error);
      PClip propGetClip(const AVSMap* map, const char* key, int index, int* error);
      const PVideoFrame propGetFrame(const AVSMap* map, const char* key, int index, int* error);

        Property read functions.
        Since properties can be arrays, index should be specified.
        Use index = 0 for getting the value for a non-array property, in reality these
        properties are a size=1 arrays.
        Funtion 'propGetData' can be used for both strings and for generic byte arrays.
        Variable 'error' returns an error code of failure (0=success):
          peUnset: key does not exists
          peType: e.g read integer from a float property,
          peIndex: property array index out of range)
        Error enums are defined here:
          avisynth.h CPP interface:
            typedef enum AVSGetPropErrors {
              peUnset = 1,
              peType = 2,
              peIndex = 4
            } AVSGetPropErrors;
          avisynth_c.h C interface:
            enum {
              AVS_GETPROPERROR_UNSET = 1,
              AVS_GETPROPERROR_TYPE = 2,
              AVS_GETPROPERROR_INDEX = 4
            };

      int propGetDataSize(const AVSMap* map, const char* key, int index, int* error);
        returns the string length or data size of a ptData typed element

      int propSetInt(AVSMap* map, const char* key, int64_t i, int append);
      int propSetFloat(AVSMap* map, const char* key, double d, int append);
      int propSetData(AVSMap* map, const char* key, const char* d, int length, int append);
      int propSetClip(AVSMap* map, const char* key, PClip& clip, int append);
      int propSetFrame(AVSMap* map, const char* key, const PVideoFrame& frame, int append);
        Property setter functions.
        propSetData is used for strings or for real generic byte data.
        propSetData has an extra length parameter, specify -1 for automatic string length.
        Data bytes will be copied into the property (no need to keep data for the given pointer)
        Three propery set modes supported.
        - paReplace: adds if not exists, replaces value is it already exists, losing its old value.
        - paAppend: appends to the existing property (note: they are basically arrays)
        - paTouch: do nothing if the key exists. Otherwise, the key is added to the map, with no values associated.
        See mode enums in:
          avisynth.h CPP interface:
            '''
            typedef enum AVSPropAppendMode {
              paReplace = 0,
              paAppend = 1,
              paTouch = 2
            } AVSPropAppendMode;
            '''
          or
          avisynth_c.h C interface:
            '''
            enum {
              AVS_PROPAPPENDMODE_REPLACE = 0,
              AVS_PROPAPPENDMODE_APPEND = 1,
              AVS_PROPAPPENDMODE_TOUCH = 2
            };
            '''

      const int64_t *propGetIntArray(const AVSMap* map, const char* key, int* error);
      const double *propGetFloatArray(const AVSMap* map, const char* key, int* error);
        Get the pointer to the first element of array of the given key.
        Use 'propNumElements' for establishing array size and valid index ranges.

      int propSetIntArray(AVSMap* map, const char* key, const int64_t* i, int size);
      int propSetFloatArray(AVSMap* map, const char* key, const double* d, int size);
        If an array is already available in the application, these functions provide
        a quicker way for setting the properties than to insert them one by one.
        No append mode can be specified, if property already exists it will be overwritten.
        Return value: 0 on success, 1 otherwise

      void clearMap(AVSMap* map);
        Removes all content from the property set.

      AVSMap* createMap();
      void freeMap(AVSMap* map);
        these are for internal use only

    [C interface]
    - Functions and enums are defined avisynth_c.h
    - New: frame propery support with NewVideoFrameP and property getter/setter/info helpers
    - Old-New: moved from IScriptEnvironment2:
        avs_get_env_property (note: this is for system properties)
        avs_pool_allocate, avs_pool_free (buffer pools)
        avs_get_var versions distinctly named: avs_get_var_try, avs_get_var_bool,
        avs_get_var_int, avs_get_var_double, avs_get_var_string, avs_get_var_long

    - new video frame creator functions:
        avs_new_video_frame_p
        avs_new_video_frame_p_a

      They return and empty video frame but with frame properties copied from the source parameter.

        AVS_VideoFrame * AVSC_CC avs_new_video_frame_p(const AVS_VideoInfo* vi, AVS_VideoFrame *propSrc)
        AVS_VideoFrame * AVSC_CC avs_new_video_frame_p_a(AVS_ScriptEnvironment * p, const AVS_VideoInfo * vi, AVS_VideoFrame *propSrc, int align)

      NULL as propSrc will behave like old avs_new_video_frame and avs_new_video_frame_a

    - AVS_VideoFrame struct extended with a placeholder field for 'properties' pointer
    - avs_copyFrameProps
    - avs_getFramePropsRO, avs_getFramePropsRW
    - avs_propNumKeys, avs_propGetKey, avs_propNumElements, avs_propGetType, avs_propGetDataSize
    - avs_propGetInt, avs_propGetFloat, avs_propGetData, avs_propGetClip, avs_propGetFrame, avs_propGetIntArray, avs_propGetFloatArray
    - avs_propSetInt, avs_propSetFloat, avs_propSetData, avs_propSetClip, avs_propSetFrame, avs_propSetIntArray, avs_propSetFloatArray
    - avs_propDeleteKey, avs_clearMap

    See their descriptions above, names are similar to the CPP ones.

    [AviSynth scripting language]

    Frame properties read-write possible only within runtime functions.
    Input value of setter functions are to be come from the return value of "function objects"

    Property setter function names begin with propSet
      - property value is given by the return value of a function object
        Parameters:
          clip c,
          string key_name,
          function object,
          int "mode"
            0=replace (default), 1=append, 2=touch
            There is no append mode for inserting a full array into the property.

          "propSet" csn[mode]i
            generic property setter, automatic type recognition
          "propSetInt" csn[mode]i
            accepts only integer results from function
          "propSetFloat" csn[mode]i
            accepts only float results from function
          "propSetString" csn[mode]i
            accepts only string results from function
          "propSetArray" csn
            accepts only array type results from function

      - Sets a property, its value is given directly

        "propSet" csi[mode]i
        "propSet" csf[mode]i
        "propSet" css[mode]i
        "propSet" csa
          note: array must contain only the similarly typed values, e.g. cannot mix strings with integers.

        Parameters:
          clip c,
          string key_name,
          value (type of integer, float, string and array respectively),
          int "mode"
            0=replace (default), 1=append, 2=touch
            There is no append mode for inserting a full array into the property.

    Delete a specific property entry
      "propDelete" cs

       parameters:
         clip c,
         string key_name,

    Clear all properties for a given video frame
      "propClearAll" c

       parameters:
         clip c

    Reading properties
       Common parameters:
         clip c,
         string key_name,
         integer "index", (default 0): for zero based indexing array access
         integer "offset" (default 0), similar to the other runtime functions: frame offset (e.g. -1: previous, 2: next next)

      "propGetAny" cs[index]i[offset]i
        returns the automatically detected type
      "propGetInt" cs[index]i[offset]i
        returns only if value is integer, throws an error otherwise
      "propGetFloat" cs[index]i[offset]i
        returns only if value is float, throws an error otherwise
      "propGetString"cs[index]i[offset]i
        returns only if value is string, throws an error otherwise
      "propGetAsArray" cs[offset]i
        returns an array. For a single property array size will be 1. (only in array-aware AviSynth+ versions)


    Reading all properties
      "propGetAll" c[offset]i

      (Only in array-aware AviSynth+ versions)
      Returns all frame properties in an array of [key-value] pairs. Array size will be 'numProps'
      Each key-value pair is contained in a two dimensional subarray.
      If the property value for a given key is an array again then "value" will be an array as well.
      Once you have the array with all properties you can access them with the "associative" feature of AviSynth array access

      ScriptClip("""last.propSet("cica","hello"+String(current_frame)).\
        propSetInt("test_i1",function[](clip c) { return current_frame*3 }).\
        propSet("test_i2", current_frame * 2) """)
      ScriptClip("""p = propGetAll() \
        SubTitle("size:" + String(p.ArraySize()) + " " + \
                           String(p["test_i1"]) + " " + \
                           String(p["cica"]) + " " + \
                           String(p["test_i2"]))""")
      ScriptClip("""p = propGetAll() \
        SubTitle("size:" + String(p.ArraySize()) + " " + \
        String(p[0,1]) + " " + \
        String(p[1,1]) + " " + \
        String(p[2,1]), x=0, y=20)""")

    Lists all properties to screen (a debug filter)
      "propShow" c[size]i[showtype]b

      integer "size" default(16)
        font size to use (the "Text" filter is used for display, sizes are of limited set)

      bool "showtype" default (false)
        if true, the data type in parenthesis appears next to the property key name

      Listing appears as a name = value list. Arrays values are put between [ and ]
      Top line contains number is properties. If no properties found, nothing is displayed.

    Other helper function
      "propGetDataSize" cs[index]i[offset]i
        returns the size of the string or underlying data array

      "propNumElements" cs[offset]i
        returns the array size of a given property. 1=single value

      "propNumKeys" c[offset]i
        returns number of entries (keys) for a frame

      "propGetKeyByIndex" c[index]i[offset]i
        returns the key name for the Nth property (zero based, 0<=index<propNumKeys)

      "propGetType" cs[offset]i
        returns the type of the given key
            unset: 0
            integer: 1
            float: 2
            string: 3
            clip: 4
            frame: 5

  Example 1:
  '''
    ColorBars()

    # just practicing with function objects
    ScriptClip(function[](clip c) { c.Subtitle(String(current_frame)) })

    # write frame properties with function object
    ScriptClip("""propSetInt("frameprop_from_str",func(YPlaneMax))""")
    # write frame properties with traditional script string
    ScriptClip(function[](clip c) { propSetInt("frameluma_sc_func",func(AverageLuma)) })

    # read frame properties (function object, string)
    ScriptClip(function[](clip c) { SubTitle(string(propGetInt("frameprop_from_str")), y=20) })
    ScriptClip("""SubTitle(string(propGetInt("frameluma_sc_func")), y=40)""")

    return last
  '''

  Example 2: (long - require NEW_AVSVALUE build - default on POSIX - becasue of arrays)
      '''
      ColorBars(width=640, height=480, pixel_type="yv12", staticframes=true)

      ScriptClip(function[](clip c) { propSetString("s",function[](clip c) { return "Hello " + string(current_frame) }) })
      ScriptClip(function[](clip c) { propSetString("s",function[](clip c) { return "Hello array element #2 " }, mode=1) })
      ScriptClip(function[](clip c) { propSetString("s",function[](clip c) { return "Hello array element #3 "}, mode=1 ) })

      ScriptClip(function[](clip c) { propSetString("s2",function[](clip c) { return "Another property "} ) })

      ScriptClip(function[](clip c) { propSetInt("s_int",function[](clip c) { return current_frame*1 }) })
      ScriptClip(function[](clip c) { propSetInt("s_int",function[](clip c) { return current_frame*2 }, mode=1) })
      ScriptClip(function[](clip c) { propSetInt("s_int",function[](clip c) { return current_frame*4 }, mode=1 ) })

      ScriptClip(function[](clip c) { propSetFloat("s_float",function[](clip c) { return current_frame*1*3.14 }) })
      ScriptClip(function[](clip c) { propSetFloat("s_float",function[](clip c) { return current_frame*2*3.14 }, mode=1) })
      ScriptClip(function[](clip c) { propSetFloat("s_float",function[](clip c) { return current_frame*3*3.14 }, mode=1 ) })

      ScriptClip(function[](clip c) { propSetArray("s_float_arr",function[](clip c) { return [1.1, 2.2] } ) })
      ScriptClip(function[](clip c) { propSetArray("s_int_arr",function[](clip c) { return [-1,-2,-5] } ) })
      ScriptClip(function[](clip c) { propSetArray("s_string",function[](clip c) { return ["ArrayElementS_1", "ArrayElementS_2"] } ) })
      #ScriptClip("""propDelete("s")""")
      ScriptClip(function[](clip c) {
        y = 0
        SubTitle("Prop Key count =" + String(propNumKeys), y=y)
        y = y + 15
        numKeys = propNumKeys() - 1
        for ( i = 0 , numKeys) {
          propName = propGetKeyByIndex(index = i)
          propType = propGetType(propName)
          SubTitle("#"+String(i) + " property: '" + propName + "', Type = " + String(propType) , y=y)
          y = y + 15

          for(j=0, propNumElements(propName) - 1) {
            SubTitle("element #" + String(j) + ", size = " + String(propType == 3 ? propGetDataSize(propName, index=j) : 0) + ", Value = " + String(propGetAny(propName, index=j)), y = y)
            #SubTitle("element #" + String(j) + " size = " + String(propType == 3 ? propGetDataSize(propName, index=j) : 0) + ", Value = " + String(propGetAny(propName, index=j)), y = y)
            y = y + 15
          }

        }
        return last
      })

      ScriptClip(function[](clip c) {
        a = propGetAsArray("s")
        y = 100
        x = 400
        SubTitle(string(a.ArraySize()), x=x, y=y)
        for(i=0, a.ArraySize()-1) {
          SubTitle("["+String(i)+"]="+ String(a[i]),x=x,y=y)
          y = y + 15
        }
      return last
      })

      # get int array one pass
      ScriptClip(function[](clip c) {
        a = propGetAsArray("s_int")
        y = 440
        x = 400
        SubTitle("Array size=" + string(a.ArraySize()), x=x, y=y)
        y = y + 15
        for(i=0, a.ArraySize()-1) {
          SubTitle("["+String(i)+"]="+ String(a[i]),x=x,y=y)
          y = y + 15
        }
      return last
      })

      # get float array one pass
      ScriptClip(function[](clip c) {
        a = propGetAsArray("s_float")
        y = 440
        x = 200
        SubTitle("Array size=" + string(a.ArraySize()), x=x, y=y)
        y = y + 15
        for(i=0, a.ArraySize()-1) {
          SubTitle("["+String(i)+"]="+ String(a[i]),x=x,y=y)
          y = y + 15
        }
      return last
      })

      # get string array
      ScriptClip(function[](clip c) {
        a = propGetAsArray("s_stringa")
        y = 440
        x = 000
        SubTitle("Array size=" + string(a.ArraySize()), x=x, y=y)
        y = y + 15
        for(i=0, a.ArraySize()-1) {
          SubTitle("["+String(i)+"]="+ String(a[i]),x=x,y=y)
          y = y + 15
        }
      return last
      })
    '''

- New function:
  SetMaxCPU(string feature)

  string "feature"

    "" or "none" for zero SIMD support, no processor flags are reported
    "mmx", "sse", "sse2", "sse3", "ssse3", "sse4" or "sse4.1", "sse4.2", "avx, "avx2"

    parameter is case insensitive.
    Note: "avx2" triggers FMA3 flag as well.

  Processor options w/o any modifier will limit the CPU flag report to at most the processor level.
  When "feature" is ended by '+', relevant processor feature flag will be switched on
  When "feature" is ended by '-', relevant processor feature flag will be removed
  Multiple options can be put in a comma separated list. They will evaluated in that order.

  Examples:
    SetMaxCPU("SSE2") reports at most SSE2 processor (even if AVX2 is available)
    SetMaxCPU("avx,sse4.1-") limits to avx2 but explicitely removes reporting sse4.1 support
    SetMaxCPU("none,avx2+") limits to plain C, then switches on AVX2-only support

- Script array for NEW_AVSVALUE define are working again. (default in Linux build - experimental)
  Memo:
    Compiler define NEW_AVSVALUE means script arrays
    - AVSValue deep copy for arrays (arrays in arrays in ...)
    - untyped and unconstrained element number
    - access with indexes or in a dictionary-like associative way
      array_variable = [[1, 2, 3], [4, 5, 8], "hello"]
      dictionary = [["one", 1], ["two", 2]]
      empty = []
      subarray = array_variable[0]
      val = subarray[2]
      val2 = array_variable[1, 3]
      str = array_variable[2]
      n = ArraySize(array_variable) #3
      n2 = ArraySize(empty) #0
      val3 = dictionary["two"]
    - arrays as filter parameters(named and unnamed)
      new 'a' type or use '.+' or '.*' and check AVSValue IsArray()
    - Concept is incompatible with avs 2.5 plugins due to their 'baked' interface code
    - Demo script (to be cleaned up)
      '''
      ColorBars()
      clip=last
      a = [[1,2],[3,4]]
      aa = [1]
      b = a[1,1] + ArrayGet(a, 1,0) + aa[0]

      empty_array = []
      empty_array_2 = empty_array
      #n3 = empty_array_2.ArrayGet(0) # array index out out range error!

      black_yuv_16 = [0,32768,32768]
      grey_yuv_16 = [32768,32768,32768]
      white_yuv_16 = [65535,32768,32768]
      aSelectColors = [\
        ["black", black_yuv_16],\
        ["grey", grey_yuv_16],\
        ["white",white_yuv_16],\
        ["empty",empty_array]\
      ]
      test_array = [99, 1.0, "this is a string"] # mixed types
      test_array2 = [199, 2.0, "This is a string"]

      n = ArraySize(test_array) # 3
      n2 = ArraySize(empty_array_2) # 0
      sum = FirstNSum(grey_yuv_16,2)
      b = b

      clip = clip.Text(e"Array size = " + String(n) +\
       e"\n Empty array size = " + String(n2) +\
       e"\n sum = " + String(sum) +\
       e"\n b = " + String(b) +\
       e"\n white_yuv_16[1]=" + String(aSelectColors["white"][1]) + \
       e"\n [0]=" + String(ArrayGet(test_array,0)) + \
       e"\n [1]=" + String(ArrayGet(test_array,1)) + \
       e"\n [2]=" + ArrayGet(test_array,2), lsp=0, bold=true, font="info_h")

      return clip

      function FirstNSum(array x, int n)
      {
        a = 0
        for (i=0, x.ArraySize()-1) {
          a = a + x[i]
        }
        return a
      }
      '''
- Fix: Mix/Max Runtime function 32bit float chroma: return -0.5..0.5 range (was: 0..1 range)
- AviSynth+ enhancements by Nekopanda (Neo fork)
  - Allow multiple prefetchers (MT) (mentioned earlier)
  - Multithreading and deadlock fixes for ScriptClip
    (originally I intended to pull only Neo changes which were fixing an old AVS+ bug,
     namely ScriptClip and multithreading. But I was not able to do that without pulling
     nearly everything from Neo)
  - Caching enhancements.
    SetCacheMode(0) or SetCacheMode(CACHE_FAST_START) start up time and size balanced mode
    SetCacheMode(1) or SetCacheMode(CACHE_OPTIMAL_SIZE) slow start up but optimal speed and cache size
    Latter can do wonders especially at really low memory environment
  - ScriptClip and variable stability in multithreading.
    Compared to Neo, I extended it a bit.
    Regarding visibility of variables: I had to change back from Neo's new default behaviour,
    which was similar to GRunT's local=true and yielded incompatibility with the past.
    So scripts written on the assumption of local = false did not work.
    Neo's (valid) point: they would not allow the following script to show the behavior to print "3".
    '''
      # prints 3 - Avisynth default but seems incorrect
      global foo=2
      function PrintFoo(clip c)
      { c.ScriptClip("Subtitle(string(foo))", local = false) }
      Version()
      PrintFoo()
      foo = 3
      last

      # prints 2 - Neo's default behaviour
      global foo=2
      function PrintFoo(clip c)
      { c.ScriptClip("Subtitle(string(foo))", local = true) }
      Version()
      PrintFoo()
      foo = 3
      last
    '''

    So all runtime filters* got a bool "local" parameter which acts same as in GRunT
    * ConditionalSelect, ConditionalFilter, ScriptClip, ConditionalReader, FrameEvaluate,
      WriteFile, WriteFileIf, WriteFileStart, WriteFileEnd

    If local=true the filter will evaluate its run-time script in a new variable scope,
    avoiding unintended sharing of variables between run-time scripts.
    (As of current state (20200328): Neo's WriteFileStart and WriteFileEnd works like
    local=false, in Avisynth compatible mode; all other runtime filters work in local=true mode in Neo)

    In our present Avisynth+ all runtime filters are compatible with the usual behaviour,
    but one can set the other mode by "local=true" parameter. This is when script is passed as string
    Except: when the script parameter is not a string but a function (yes! Nekopanda made it available!)
    then we in classic Avs! (haha, Classic+) kept Neo's new recommendation
    and the default value of "local" is true.

    (as a memo, ConditionalFilter still has the GRunT-like "shortcut" style parameter for bool results which implies "=" and "true"
     and parameter "condvarsuffix" for ConditionalReader)
  - UseVar, special filter, opens a clean variable environment in which only the
    variables in the parameter list can be seen.

  - "escaped" string constants: with e prefix right before the quotation mask
    n"Hello \n" will store actual LF (10) control character into the string
    \n \r \t \0 \a \f \\ and \" are converted
  - Introduce function objects into scripts
    Functions can appear as standard Avisynth variables and parameters (AVSValue type='n')
    https://github.com/nekopanda/AviSynthPlus/wiki/Language-New-Features
    Even with variable capture [] (like in GRuntT args)

  - Filter graph. Switch it on by putting SetGraphAnalysis(true) at the beginning of the script.
    Dump to text file with DumpFilterGraph. E.g. DumpFilterGraph("graph.txt", mode=2)
    Output is in "dot" format, it can be converted to an image with Graphviz as follows:
    '''
    dot -Tsvg graph.txt -o graph.svg
    '''

    SetGraphAnalysis (bool)

      Enables (True) or disables (False) graph node insertion into the instantiated filter.
      To output a filter graph, a graph node must be inserted in the filter.
      When a graph node is inserted, performance may decrease slightly due to the increase of internal function calls.
      (In most cases, there is no observable performance degradation.)

    DumpFilterGraph (clip, string "outfile", int "mode", int "nframes", bool "repeat")

      Outputs a filter graph.

      clip
          Clip to output filter graph
      string outfile = ""
          Output file path
      int mode = 0 *
      int nframes = -1
          Outputs the filter graph when processing the specified frame. The cache size and memory usage of each filter at that time are output together. This is effective when you want to know the memory usage of each filter. If -1, output when DumpFilterGraph is called (before the frame is processed).
      bool repeat = false
          Valid only when nframes> 0. Outputs a filter graph repeatedly at nframes intervals.

  - Frame properties (still from Neo!)
    (experimental, we have planned it in Avs+, probably we'll try to follow the
    VapourSynth methods(?))

20200322 3.6.0
--------------
- Fix: Multithreading enhancements and fixes (Nekopanda, from Neo fork)
  - Fix old ScriptClip (runtime filters) issue
    In this example "current_frame" variable was not seen by YDifferenceFromPrevious scripted within SubTitle
    resulting in "ERROR: Plane Difference: This filter can only be used within run-time filters" message
    Now this script finally works:
      SetLogParams("log.txt", LOG_DEBUG)
      ColorBars(width=640, height=480, pixel_type="yv12")
      ScriptClip(last, "Subtitle(String(YDifferenceFromPrevious))")
      Prefetch(4)
  - Fix deadlock of ScriptClip on MT
  - MT improvement
    - Allow multiple Prefetchers
    - Add argument to Prefetch to change # of prefetch frames without changing # of threads

    Prefetch (clip c, int threads, int "frames")

    In the original Plus, you could use only one Prefetch, but you can use any number of CUDA versions.
    Also, an argument has been added to specify the number of frames to prefetch.
    Prefetch (1,4) # Make 1 thread stand and prefetch 4 frames
    By doing so, flexible parallelization configuration is possible, such as pipeline parallelization.

    threads
    Number of threads. If it is 0, it passes without doing anything.

    frames
    Number of frames to prefetch.
    Again, if it is 0, it passes without doing anything.

- Fix: BuildPixelType: chroma subsampling of sample clip was ignored.
- POSIX: better behaviour under non-Windows because of having multiple sized fixed fonts, not only a single size=20 one.
  e.g. MessageClip(), Info(), Version(), ColorYUV "show", internal ApplyMessage
- Text filter:
  - font types with
    - "Terminus" fixed fonts added (12-14-16-18-20-22-24-28-32, regular + bold)
    - "Info_h" good old 10x20 fixed font kept under this name
  - much more international unicode characters (1354), use utf8=true under Windows
  - use fontname parameter (default "Terminus", other choice is "info_h")
  - use font_filename parameter (accepts BDF fonts at the moment - import is probably not too smart but worked for Terminus)
  - use size parameter (12 to 32, if no size is available, a smaller one is chosen but at least the smallest one)
  - new parameter: bold (default false)
- Info() filter: when parameter "size" < 0, font is automatically enlarged over 640x480
  (POSIX limit: minimum size is 12, maximum size is 32 - limited by available fixed fonts)")
- SIL OPEN FONT LICENSE added because of usage of Terminus fonts)
- able to build w/o GDI and font rendering engine under Windows, so that text-overlay filters
  work like in POSIX version of AviSynth+ (mainly for my development test)
  Use with NO_WIN_GDI define.
- Fix: ReplaceStr when the pattern string to be replaced is empty
- New:
  Exist() to have bool utf8 parameter
  This is another function to have utf8 option:
  Usage: b = Exist("Здравствуй.mkv",utf8=true). Avs file is saved as utf8 w/o BOM
- Fix: broken Exist for directories (regression appeared in 3.5.0)
- Fix: ColorYUV: really disable variable search when parameter "conditional" is false
- Development:
  ScriptEnvironment::VSprintf: parameter (void *) is changed back to va_list.
  May affect C interface (avs_vsprintf) and CPP interface (ScriptEnvironment::VSprintf)
- Enhanced: Planar RGB to YUV 444 10-14 bits: more precision (32 bit float internally)
- Enhanced: Planar RGB to YUV 444 10-16 bits: AVX2 (speed improvement)

20200302 3.5.0
--------------
- New: Native Linux, macOS, and BSD support.
- Fix: ConvertBits 32->8 for extremely out of range float pixel values.
  When pixel value in a 32 bit float format video was way out of range and greater than 128 (e.g. instead of 0 to 1.0 for Y plane) then the ConvertBits(8) had artifacts.
- Fix potential crash on exit or cache shrink (linux/gcc only?)
- Layer: support RGB24 and RGB48 (internally processed as Planar RGB - lossless pre and post conversion)
- Fix: RGBP to 444 8-14bit right side artifacts at specific widths
- Fix: "scalef" and "scaleb" for 32 bit input, when scale_inputs="floatf" produced wrong result
- Fix: missing rounder in V channel calculation of PlanarRGB->YUV 8-14bits SSE2 code
- Overlay: show error when Overlay is fed with clips with different bit depths
- New function:
  bool IsVersionOrGreater(int majorVersion, int minorVersion [,int bugfixVersion]) function
  Returns true if the current version is equal or greater than the required one in the parameters.
  The function is checking the current version against the given parameters (similar to a Windows API function)
  e.g. IsVersionOrGreater(3, 4) or IsVersionOrGreater(3, 5, 8)
- New: "Expr" helpers:
  - Constants "yrange_min", "yrange_half", "yrange_max"
    Unlike the luma/chroma plane adaptive "range_min", "range_half", "range_max" these constants always report the luma (Y) values
  - new parameter: bool clamp_float_UV (default false)
    this parameter affects clamping of chroma planes: chroma is clamped between 0..1.0 instead of -0.5..0.5s
  - "clamp_float" is not ignored (and set to true) when parameter "scale_inputs" auto-scales 32 bit float type pixels
  - New "yscalef" and "yscaleb" keywords similar to "scalef" and "scaleb" but scaling is forced to use rules for Y (non-UV) planes
  - new allowed value "floatUV" for scale_inputs.
    In short: chroma pre-shift by 0.5 for 32 bit float pixels
    Affects the chroma plane expressions of 32 bit float formats.
    Shifts the input up by 0.5 before processing it in the expression, thus values from -0.5..0.5 (zero centered) range are converted to the 0..1 (0.5 centered) one.
    Since the expression result internally has 0..1.0 range, this then is shifted back to the original -0.5..0.5 range. (since 2.2.20)
    Note: predefined constants such as cmin, cmax, range_min, range_max and range_half will be shifted as well, e.g. the expression will see range_half = 0.5
  - These modifications are similar to Masktools2 2.2.20+
- Fix: TemporalSoften possible access violation after SeparateFields (in general: after filters that only change frame pitch)
- Fix: Shibatch.DLL Access Violation crash when exit when target rate is the same as vi.audio_samples_per_second or audio_samples_per_second is 0
- Build system: Cmake: use platform toolset "ClangCL" for using built-in Clang support of Visual Studio.
  Since VS2019 v16.4 there is LLVM 9.0 support.
  Use: Tools|Get Tools and Features|Add Individual Components|Compilers, build tools, and runtimes
       [X] C++ Clang compiler for Windows
       [X] C++ Clang-cl for v142 build tools (x64/x86)
  (for LLVM Clang installed separately, please use llvm or LLVM - no change in its usage)
- New: AddBorders, LetterBox: new color_yuv parameter like in BlankClip
- Fix: Resizers to really resize alpha channel (YUVA, RGBPA)
- Fix: crash when outputting VfW (e.g. VirtualDub) for YUV444P16, other fixes for r210 and R10k formats
- WavSource: really use "utf8" parameter, fix some debug asserts
- TimeStrech: pass internal errors as Avisynth exception text (e.g. proper "Excessive sample rate!" instead of "unhandled C++ error")

20191021 3.4.0
--------------

- Merges in the MT branch, the current state of pinterf/MT, and packaging fixes
- Development HEAD is the master repo again in https://github.com/AviSynth/AviSynthPlus
- Bumps version to 3.4

20190829 r2915
--------------
- Changed: Trim, FreezeFrame, DeleteFrame, DuplicateFrame, Reverse and Loop are using frame cache again (similar to classic Avs 2.6)
- Enhanced: Expr: faster exp, log, pow for AVX2 (sekrit-twc)
- ConditionalReader: allow empty value in text file when TYPE string
- Fix: Expr: fix non-mod-8 issues for forced RGB output and YUV inputs
- New: AviSource support v308 and v408 format (packed 8 bit 444 and 4444)
- Fix: AviSource v410 source garbage (YUV444P10)
- Fix: Expr: when using parameter "scale_inputs" and the source bit depth conversion occured, predefined constants
  (ymin/max, cmin/max, range_min/max/half) would not follow the new bit depth
- Fix: ConvertToRGB from 32bit float YUV w/ full scale matrixes (pc.601, pc.709, average)
- Fix: FlipHorizontal RGB48/64 artifacts
- Enhanced: a bit quicker FlipHorizontal
- Fix: RGB64 Blur leftmost column artifact
- Enhanced: quicker RGB24/48 to Planar RGB for AVX2 capable processors
- Fix: Strip alpha channel when origin is YUVA and using ConvertToYV12/ConvertToYV16/ConvertToYV24 funtions
- Fix: garbage with ConvertToYUY2 from 8 bit YUVA colorspaces
- Enhanced: Colorbars to accept RGB24, RGB48, YV411 and 4:2:2 formats for pixel_type (now all colorspaces are supported)
- Fix: shifted chroma in ColorBars and ColorBarsHD for YUV444PS
- Fix: ConvertToY8, ConvertToYV12, ConvertToYV16, ConvertToYV24 are now allowed only for 8 bit inputs.
  Formerly these functions were allowed for 10+ bit colorspaces but were not converted to real 8 bit Y8/YV12/16/24.
  Use ConvertToY, ConvertToYUV420, ConvertToYUV422, ConvertToYUV444 instead which are bit depth independent
- New parameter in ColorYUV, RGBAdjust, Overlay, ConditionalReader.
    string "condvarsuffix"
  Allows multiple filter instances to use differently named conditional parameters.
  Prevents collision and overwrite of variables which are used by different ConditionalReader instances.
  See Conditional Variables section of http://avisynth.nl/index.php/ColorYUV.
  How does it work: when reading the global variables, the "condvarsuffix" parameter is appended to the variable name.
  E.g. ColorYUV will read "coloryuv_gain_y_a" instead of "coloryuv_gain_y" when condvarsuffix = "_a" is provided for ColorYUV.
  In the matching ConditionalReader one have to use the modified name as well:
      ConditionalReader("coloryuvoffset.txt", "coloryuv_gain_y", false, CondVarSuffix = "_a") # "_a" is added here by parameter
  or specify the suffixed name directly:
      ConditionalReader("coloryuvoffset.txt", "coloryuv_gain_y_a", false) # "_a" is added here manually

  Example:
    Colorbars(512,256).ConvertToYV12.Trim(0,299)
    ConditionalReader("coloryuvoffset.txt", "coloryuv_gain_y", false)
    a=ColorYUV(cont_y=10, conditional=true)

    Colorbars(512,256).ConvertToYV12.Trim(0,299)
    ConditionalReader("coloryuvoffset2.txt", "coloryuv_gamma_y", false, condvarsuffix="_a")
    b=ColorYUV(cont_y=10, conditional=true, condvarsuffix="_a") # will read coloryuv_gain_y_a, coloryuv_gamma_y_a, etc.

    Stackvertical(a,b)

- Fix: ColorBars: pixel_type planar RGB will set alpha to 0 instead of 255, consistent with RGB32 Alpha channel
- Fix: text colors for YUV422PS - regression since r2728 (zero-centered chroma)
- New: VirtualDub2 to display 8 bit planar RGB (needs up-to-date VirtualDub2 as well)
  VfW interface to negotiate 8 bit Planar RGB(A) with FourCCs: G3[0][8] and G4[0][8], similar to the 10-16 bit logic
  (When you would still stick with RGB24/RGB32/RGB64 export, use OPT_Enable_PlanarToPackedRGB = true)
- Fix: planar RGBA Alpha on VfW was uninitialized because it wasn't filled.
- Layer: big update
  Previously Layer was working only for RGB32 and YUY2. Overlay was used primarily for YUV. Now Layer accepts practically all formats (no RGB24).
  Note that some modes can be similar to Overlay, but the two filters are still different.
  Overlay accepts mask clip, Layer would use existing A plane.
  Overlay "blend" is Layer "add", Overlay "add" is different.
  Lighten and darken is a bit different in Overlay.
  Layer has "placement" parameter for proper mask positioning over chroma.

  - Support for all 8-32 bit Y and planar YUV/YUVA and planar RGB/RGBA formats
    When overlay clip is YUVA and RGBA, then alpha channels of overlay clip are used (similarly to RGB32 and RGB64 formats)
    Non-alpha plane YUV/planar RGB color spaces act as having a fully transparent alpha channel (like the former YUY2 only working mode)

    Note: now if destination is YUVA/RGBA, the overlay clip also has to be Alpha-aware type.
    Now A channel is not updated for YUVA targets, but RGBA targets do get the Alpha updated (like the old RGB32 mode did)
    Todo: allow non-Alpha destination and Alpha-Overlay
  - New parameter: float "opacity" (0.0 .. 1.0) optionally replaces the previous "level". Similar to "opacity" in "Overlay"
    For usage of "level" see http://avisynth.nl/index.php/Layer
    "opacity" parameter is bit depth independent, one does not have to fiddle with it like had to with level (which was maxed with level=257 when RGB32 but level=256 for YUY2/YUV)
  - threshold parameter (used for lighten/darken) is autoscaled.
    Keep it between 0 and 255, same as it was used for 8 bit videos.
  - new parameter: string "placement" default "mpeg2".
    Possible values: "mpeg2" (default), "mpeg1".
    Used in "mul", "darken" and "lighten", "add" and "subtract" modes with planar YUV 4:2:0 or 4:2:2 color spaces (not available for YUY2)
    in order to properly apply luma/overlay mask on U and V chroma channels.
  - Fix some out-of-frame memory access in YUY2 C code
  - Fix: Add proper rounding for add/subtract/lighten/darken calculations. (YUY2, RGB32, 8 bit YUV and 8 bit Planar RGB)
  - Fix: "lighten" and "darken" gave different results between yuy2 and rgb32 when Threshold<>0
    Fixed "darken" for RGB32 when Threshold<>0
    Fixed "lighten" and "darken" for YUY2 when Threshold<>0
    All the above was done by specification:
    Add: "Where overlay is brigher by threshold" => e.g. Where overlay is brigther by 10 => Where overlay > src + 10
    Calculation: alpha_mask = ovr > (src + thresh) ? level : 0;
    Add: "Where overlay is darker by threshold" => e.g. Where overlay is darker by 10 => Where overlay < src - 10
    Calculation: alpha_mask = ovr < (src - thresh) ? level : 0;
    The only correct case of the above was "lighten" for RGB32, even in Classic Avisynth. Note: Threshold=0 was O.K.
  - (Just an info: existing lighten/darken code for YUY2 is still not correct, messing up chroma a bit,
     since it uses weights from even luma positions (0,2,4,...) for U, and odd luma positions (1,3,5,...) for V)
- Avisynth C interface header (avisynth_c.h):
  - cosmetics: functions regrouped to mix less AVSC_API and AVSC_INLINE, put together Avisynth+ specific stuff
  - cosmetics: remove unused form of avs_get_rowsize and avs_get_height (kept earlier for reference)
  - use #ifndef AVSC_NO_DECLSPEC for AVSC_INLINE functions which are calling API functions
  - define alias AVS_FRAME_ALIGN as FRAME_ALIGN (keep the AVS_xxxx naming convention)
  - dynamic loader (avs_load_library) uses fallback mechanism for non-existant Avisynth+ specific functions,
    in order to have Avisynth+ specific API functions safely callable even when connected to classic Avisynth DLL
    The smart fallback mechanism for Avisynth+ specific functions ensures that if the functions are not loadable,
    they will work in a classic Avisynth compatible mode:
    Example#1: e.g. avs_is_444 will call the existing avs_is_yv24 instead
    Example#2: avs_bits_per_component will return 8 for all colorspaces (Classic Avisynth supports only 8 bits/pixel)
    Affected functions and mapping:
      avs_is_rgb48, avs_is_rgb64, avs_is_yuv444p16, avs_is_yuv422p16, avs_is_yuv420p16, avs_is_y16: returns false (0)
      avs_is_yuv444ps, avs_is_yuv422ps, avs_is_yuv420ps, avs_is_y32: returns false (0)
      avs_is_yuva, avs_is_planar_rgb, avs_is_planar_rgba: returns false (0)
      avs_is_444: calls avs_is_yv24 instead
      avs_is_422: calls avs_is_yv16 instead
      avs_is_420: calls avs_is_yv12 instead
      avs_is_y: calls avs_is_y8 instead
      avs_num_components: returns 1 for y8, 4 for RGB32, 3 otherwise
      avs_component_size: returns 1 (1 bytes)
      avs_bits_per_component: returns 8 (8 bits)
- filter "Version": update year, removed avs-plus.net link
- Updated: TimeStretch plugin with SoundTouch 2.1.3 (as of 07.Jan 2019)
- Source/Build system
  - rst documentation update (qyot27) in distrib\docs\english\source\avisynthdoc\contributing\compiling_avsplus.rst
  - GCC-MinGW build (huge thanks to qyot27)
    - various source fixes for MinGW builds,
      Avisynth core compiles fine, except external plugins Shibatch and DirectShowSource
    - CMakeLists.txt updates (user selecteble CPU arch, MinGW things)
    - PluginManager.cpp: [MSVC|GCC] should only load [MSVC|GCC] plugins (qyot27)
      This commit simply tells GCC builds of AviSynth to use the value
      of the PluginDir+GCC registry entry to find plugins, and ignore
      PluginDir and PluginDir+.  Vice-versa for MSVC builds.
      C plugins are an exception to this, since those can be loaded with
      either MSVC- or GCC-built AviSynth+.
    - GCC 8.3 support
      (see in distrib\docs\english\source\avisynthdoc\contributing\compiling_avsplus.rst)
      - Howto: MSYS2/GCC: for windows based build environment see step-by-step instructions:
        https://github.com/orlp/dev-on-windows/wiki/Installing-GCC--&-MSYS2
      - CMake: choose generator "MinGW Makefiles" from CMakeGUI or
          del CMakeCache.txt
          "c:\Program Files\CMake\bin\cmake.exe" -G "MinGW Makefiles" .
        then build with
          mingw32-make -f makefile
      - todo: fix plugin DLL names
  - CMake: Visual Studio 2019 generator support, please update to CMake to 3.14.1
  - Clang (LLVM) support with Visual Studio 2019 (16.0) / 2017 (15.9.9) (Latest Clang is 8.0 at the moment)
    - CMakeLists.txt update
    - Additional source fixes.
    - Source lines for different processor targets (SSSE3 and SSE4.1) are now separated and are compiled using function attributes.
    Clang howto:
    - Install LLVM 8.0 or later (http://releases.llvm.org/download.html, Windows pre-built libraries)
    - Install Clang Power Tools & LLVM Compiler Toolchain (thx fuchanghao)
      - https://marketplace.visualstudio.com/items?itemName=caphyon.ClangPowerTools
      - https://marketplace.visualstudio.com/items?itemName=LLVMExtensions.llvm-toolchain
    - (When using CMakeGUI) After Configure/Specify generator for this project, type LLVM for "Optional Toolset to use (-T option)"
    - Known issues:
      - compiling Avisynth only .lib is generated (used for C api), .exp is missing
      - When generating assembler output linking or other errors can happen
      - LLVM 8.0 has sub-optimal avg_epu8 intrinsic "optimization", which is fixed in LLVM 9.0 (e.g. in snapshot build 21 June 2019)

20181220 r2772
--------------
- Fix: Expr: possible Expr x64 crash under specific memory circumstances
- Fix: Expr: safer code for internal variables "Store and pop from stack" (see: Internal variables at http://avisynth.nl/index.php/Expr)

20181218 r2768
--------------
- New: Expr: allow input clips to have more planes than an implicitely specified output format
  Expr(aYV12Clip, "x 255.0 /", format="Y32") # target is Y only which needs only Y plane from YV12 -> no error
- New: Expr: Y-plane-only clip(s) can be used as source planes when a non-subsampled (rgb or 444) output format implicitely specified
  Expr(Y, "x", "x 2.0 /", "x 3.0 /", format="RGBPS") # r, g and b expression uses Y plane
  Expr(Grey_r, Grey_g, Grey_b, "x", "y 2.0 /", "z 3.0 /", format="RGBPS") # r, g and b expression uses Y plane
- Fix: ConvertToYUY2() error message for non-8 bit sources.
- Fix: Y32 source to 32 bit 420,422,444 (introduced in big the zero-chroma-center transition)
- Fix: ShowY, ShowU, ShowV crash for YUV (non-YUVA) sources
- Speedup: ConvertToY12/16... for RGB or YUY2 sources where 4:4:4 or YV16 intermediate clip was used internally
  (~1.5-2x speed, was a regression in Avs+, use intermediate cache again)
- Fix: Allow ExtractY on greyscale clips
- ImageReader/ImageSource: use cache before FreezeFrame when result is a multiframe clip (fast again, regression since an early AVS+ version)
- Resizers: don't use crop at special edge cases to avoid inconsistent results across different parameters/color spaces
- Fix: Histogram 'classic': rare incomplete histogram shown in multithreading environment
- Fix: ImageReader and ImageWriter: if path is "" then it works from/to the current directory.
- GeneralConvolution: Allow 7x7 and 9x9 matrices (was: 3x3 and 5x5)
- GeneralConvolution: All 8-32 bit formats (was: RGB32 only): YUY2 is converted to/from YV16, RGB24/32/48/64 are treated as planar RGB internally
  Since 32 bit float input is now possible, matrix elements and bias parameter now is of float type.
  For 8-16 bit clips the matrix is converted to integer before use.
- GeneralConvolution: Allow chroma subsampled formats to have their luma _or_ chroma processed. E.g. set chroma=false for a YV12 input.
- GeneralConvolution: new parameters: boolean luma (true), boolean chroma(true), boolean alpha(true)
    Default: process all planes. For RGB: luma and chroma parameters are ignored.
    Unprocessed planes are copied. Using alpha=false makes RGB32 processing faster, usually A channel is not needed.
- GeneralConvolution: MT friendly parameter parsing
- New: UTF8 filename support in AviSource, AVIFileSource, WAVSource, OpenDMLSource and SegmentedAVISource
  All functions above have a new bool utf8 parameter. Default value is false.
- Experimental: new syntax element (by addewyd): assignment operator ":=" which returns the assigned value itself.
  (Assignment within an expression)
  Examples:
    w := h := 256

    b := blankclip(width=w * 2, height = h * 3, length=40, pixel_type="yv12")
    bm = blankclip(width=w, height = w).letterbox(2,0,2,0, color=$ff)
    b

    for(j = 0, 1, 1) {
        for(i = 0, 1, 1) {
            e = 0 + i * 16 + j * 16 * 4
            ce = string(e)
            c = bm.subtitle("Y = 0x" + hex(e) + " " + ce)
            eval("c" + string(i) + string(j) + " := c")
            b := b.overlay(c, x = i * w, y = j * h)
        }
    }

    cx = c00.trim(0, 9) + c01.trim(0, 9) + c10.trim(0, 9) + c11.trim(0, 9)

    b := overlay(cx, x = 0, y = w * 2)

     /* defined NEW_AVSVALUE at build */
    array = [99, 101, "303", cnt := 4]

    for(j = 0, cnt - 1, 1) {
        b := subtitle(string(array[ind := j]), x = 100, y=(j+1) * 20)
    }

    g := b.tstfunc(kf := "first", ks := "second")

    g := subtitle((s := 4) > 0 ? t := "left" : t := "right", y = 100)
    g := subtitle(string(s) + " " + t + " " + ks, y = 150)

    eval("""h := g.subtitle("G", x=200, y = 20)""")

    h.subtitle("H " + string(ind), x = 300, y = 20)


    function tstfunc(c, d, e) {
        if (f := 1 < 2) {
            c.subtitle(string(f) + e, y = 50)
        } else {
            c.subtitle(d, y = 50)
        }
    }



20180702 r2728
--------------
- New: Expr: implement 'clip' three operand operator like in masktools2
  Description: clips (clamps) value: x minvalue maxvalue clip -> max(min(x, maxvalue), minvalue)
- New: Expr: Parameter "clamp_float"
    True: clamps 32 bit float to valid ranges, which is 0..1 for Luma or for RGB color space and -0.5..0.5 for YUV chroma UV channels
    Default false, ignored (treated as true) when scale_inputs scales float
- New: Expr: parameter "scale_inputs" (default "none")

    Autoscale any input bit depths to 8-16 bit for internal expression use, the conversion method is either full range or limited YUV range.

    Feature is similar to the one in masktools2 v2.2.15

    The primary reason of this feature is the "easy" usage of formerly written expressions optimized for 8 bits.

    Use
    - "int" : scales limited range videos, only integer formats (8-16bits) to 8 (or bit depth specified by 'i8'..'i16')
    - "intf": scales full range videos, only integer formats (8-16bits) to 8 (or bit depth specified by 'i8'..'i16')
    - "float" or "floatf" : only scales 32 bit float format to 8 bit range (or bit depth specified by 'i8'..'i16')
    - "all": scales videos to 8 (or bit depth specified by 'i8'..'i16') - conversion uses limited_range logic (mul/div by two's power)
    - "allf": scales videos to 8 (or bit depth specified by 'i8'..'i16') - conversion uses full scale logic (stretch)
    - "none": no magic

    Usually limited range is for normal YUV videos, full scale is for RGB or known-to-be-fullscale YUV

    By default the internal conversion target is 8 bits, so old expressions written for 8 bit videos will probably work.
    This internal working bit-depth can be overwritten by the i8, i10, i12, i14, i16 specifiers.

    When using autoscale mode, scaleb and scalef keywords are meaningless, because there is nothing to scale.

    How it works:
    - This option scales all 8-32 bit inputs to a common bit depth value, which bit depth is 8 by default and can be
      set to 10, 12, 14 and 16 bits by the 'i10'..'i16' keywords
      For example: scale_inputs="all" converts any inputs to 8 bit range. No truncation occurs however (no precision loss),
      because even a 16 bit data is converted to 8 bit in floating point precision, using division by 256.0 (2^16/2^8).
      So the conversion is _not_ a simple shift-right-8 in the integer domain, which would lose precision.
    - Calculates expression (lut, lut_xy, lut_xyz, lut_xyza)
    - Scales the result back to the original video bit depth.
      Clamping (clipping to valid range) and converting to integer occurs here.

    The predefined constants such as 'range_max', etc. will behave according to the internal working bit depth

    Warning#1
    This feature was created for easy porting earlier 8-bit-video-only lut expressions.
    You have to understand how it works internally.

    Let's see a 16bit input in "all" and "allf" mode (target is the default 8 bits)

    Limited range 16->8 bits conversion has a factor of 1/256.0 (Instead of shift right 8 in integer domain, float-division is used or else it would lose presision)

    Full range 16->8 bits conversion has a factor of 255.0/65535

    Using bit shifts (really it's division and multiplication by 2^8=256.0):
      result = calculate_lut_value(input / 256.0) * 256.0
    Full scale 16-8-16 bit mode ('intf', 'allf')
      result = calculate_lut_value(input / 65535.0 * 255.0 ) / 255.0 * 65535.0

    Use scale_inputs = "all" ("int", "float") for YUV videos with 'limited' range e.g. in 8 bits: Y=16..235, UV=16..240).
    Use scale_inputs = "allf" (intf, floatf) for RGB or YUV videos with 'full' range e.g. in 8 bits: channels 0..255.

    When input is 32bit float, the 0..1.0 (luma) and -0.5..0.5 (chroma) channel is scaled
    to 0..255 (8 bits), 0..1023 (i10 mode), 0..4095 (i12 mode), 0..16383(i14 mode), 0..65535(i16 mode) then back.

    Warning#2
    One cannot specify different conversion methods for converting before and after the expression.
    Neither can you specify different methods for different input clips (e.g. x is full, y is limited is not supported).

- Fix: Expr: expression string order for planar RGB is properly r-g-b like in original VapourSynth version, instead of counter-intuitive g-b-r.
- Fix: Expr: check subsampling when a different output pixel format is given
- Fix: ColorYUV: round to avoid green cast on consecutive TV<>PC
- Enhanced: Limiter to work with 32 bit float clips
- Enhanced: Limiter new parameter bool 'autoscale' default false.
  If set, minimum/maximum luma/chroma values are treated as they were in 8 bit range (but non-integer values are allowed), limiter will autoscale it.
  Default: does not scale at all, parameters are used as-is. Parameters now are of float type to handle 32 bit float values.
- New: function bool VarExist(String variable_name)
  Checks if a variable exists
  Returns true if variable exists even if it holds 'Undefined', false otherwise
- Fix: RGBAdjust memory leak when used in ScriptClip
- Enhanced: RGBAdjust new parameter: conditional (like in ColorYUV)
  The global variables "rgbadjust_xxx" with xxx = r, g, b, a, rb, gb, bb, ab, rg, gg, bg, ag are read each frame, and applied.
  It is possible to modify these variables using FrameEvaluate or ConditionalReader.
- Enhanced: RGBAdjust: support 32 bit float ('analyze' not supported, 'dither' silently ignored)
- Enhanced: AviSource to support more formats with 10+ bit depth.
  http://avisynth.nl/index.php/AviSource

  When pixel_type is not specified or set to "FULL", AviSource will try to request the formats one-by-one in the order shown in the table below.

  When a classic 'pixel_type' shares more internal formats (such as YUV422P10 first tries to request the v210 then P210 format)
  you can specify one of the specific format directly. Note that high bit-depth RGBP is prioritized against packed RGB48/64.

  The 'FourCCs for ICDecompressQuery' column means that when a codec supports the format, it will serve the frame in that one, Avisource then will convert it to the proper colorspace.

  Full support list (* = already supported):
  'pixel_type' Avs+ Format   FourCC(s) for ICDecompressQuery
  YV24         YV24          *YV24
  YV16         YV16          *YV16
  YV12         YV12          *YV12
  YV411        YV411         *Y41B
  YUY2         YUY2          *YUY2
  RGBP10       RGBP10        G3[0][10]  r210  R10k
  r210         RGBP10        r210
  R10k         RGBP10        R10k
  RGBP         RGBP10        G3[0][10]  r210  R10k
               RGBP12        G3[0][12]
               RGBP14        G3[0][14]
               RGBP16        G3[0][16]
               RGBAP10       G4[0][10]
               RGBAP12       G4[0][12]
               RGBAP14       G4[0][14]
               RGBAP16       G4[0][16]
  RGB32        RGB32         *BI_RGB internal constant (0) with bitcount=32
  RGB24        RGB24         *BI_RGB internal constant (0) with bitcount=24
  RGB48        RGB48         BGR[48]    b48r
  RGB64        RGB64         *BRA[64]   b64a
  Y8           Y8            Y800       Y8[32][32]   GREY
  Y            Y8            Y800       Y8[32][32]   GREY
               Y10           Y1[0][10]
               Y12           Y1[0][12]
               Y14           Y1[0][14]
               Y16           Y1[0][16]
  YUV422P10    YUV422P10     v210       P210
  v210         YUV422P10     v210
  P210         YUV422P10     P210
  YUV422P16    YUV422P16     P216
  P216         YUV422P16     P216
  YUV420P10    YUV420P10     P010
  P010         YUV422P10     P010
  YUV420P16    YUV420P16     P016
  P016         YUV422P16     P016
  YUV444P10    YUV444P10     v410
  v410         YUV444P10     v410
- Changed (finally): 32bit float YUV colorspaces: zero centered chroma channels.
  U and V channels are now -0.5..+0.5 (if converted to full scale before) instead of 0..1
  Note: filters that relied on having the U and V channel center as 0.5 will fail.
  Why: the old UV 0..1 range was a very-very early decision in the high-bitdepth transition project. Also it is now
  compatible with z_XXXXX resizers (zimg image library, external plugin at the moment).
- New function: bool IsFloatUvZeroBased()
  For plugin or script writers who want to be compatible with pre r2672 Avisynth+ float YUV format:
    Check function availablity with FunctionExists("IsFloatUvZeroBased").
    When the function does not exists, the center value of 32 bit float U and V channel is 0.5
    When IsFloatUvZeroBased function exists, it will return true (always for official releases) if U and V is 0 based (+/-0.5)
- Fix: RGB64 Turnleft/Turnright (which are also used in RGB64 Resizers)
- Fix: Rare crash in FrameRegistry
- Enhanced: Allow ConvertToRGB24-32-48-64 functions for any source bit depths
- Enhanced: ConvertBits: allow fulls-fulld combinations when either clip is 32bits
  E.g. after a 8->32 bit fulls=false fulld=true:
  Y: 16..235 -> 0..1
  U/V: 16..240 -> -0.5..+0.5
  Note: now ConvertBits does not assume full range for YUV 32 bit float.
  Default values of fulls and fulld are now true only for RGB colorspaces.
- Fix: couldn't see variables in avsi before plugin autoloads (colors_rgb.avsi issue)
- Fix: LoadVirtualdubPlugin: Fix crash on exit when more than one instances of a filter was used in a script
- New: LoadVirtualdubPlugin update:
  - Update from interface V6 to V20, and Filtermod version 6 (partial)
  - VirtualDub2 support with extended colorspaces
    Allow RGB24, RGB48, RGB64 besides RGB32
    AutoConvert 8 bit Planar RGB to/from RGB24, RGBPA to/from RGB32 (lossless)
    AutoConvert RGB48 and 16 bit Planar RGB(A) to/from RGB64 (lossless)
    Support YUV(A) 8 bits: YV12, YV16, YV24, YV411, YUVA420P8, YUVA422P8, YUVA444P8
    Support YUV(A) 10-16 bits (properly set "ref_x" maximum levels, no autoconvert)
  - Supports prefetchProc2 callback (API >= V14 and prefetchProc2 is defined) for multiple input frames from one input clip
    PrefetchFrameDirect and PrefetchFrame are supported. PrefetchFrameSymbolic not supported
  - Supports prefetchProc callback (API >= V12 and prefetchProc is defined)
  - Supports when filter changes frame count of the output clip
  - Extra filter parameter added at the end of filter's (unnamed) parameter list
    Imported Virtualdub filters are getting and extra named parameter to the end:
      String [rangehint]
    This parameter can tell the filter about a YUV-type clip colorspace info
    Allowed values:
      "rec601": limited range + 601
      "rec709": limited range + 709
      "PC.601": full range + 601
      "PC.709": full range + 709
      ""      : not defined (same as not given)
    Parameter will be ignored when clip is non-YUV
    How it works: the hint will _not_ change the internal VirtualDub colorspace
    constant (e.g. kPixFormat_YUV420_Planar -> kPixFormat_YUV420_Planar_709 will not happen).
    Instead the base color space is kept and colorSpaceMode and colorRangeMode will set in PixmapLayout.formatEx.
    Filter can either use this information or not, depending on supported API version and its implementation.
    E.g. Crossfade(20,30) -> Crossfade(20,30,"rec601") though this specific filter won't use it.
- New function: BuildPixelType

  Creates a video format (pixel_type) string by giving a colorspace family, bit depth, optional chroma subsampling and/or a
  template clip, from which the undefined format elements are inherited.
  "[family]s[bits]i[chroma]i[compat]b[oldnames]b[sample_clip]c"

  string family: YUV, YUVA, RGB, RGBA, Y
  int bits: 8, 10, 12, 14, 16, 32
  string chroma: for YUV(A) 420,422,444,411. Ignored for RGB(A) and Y
  bool compat (default false): returns packed rgb formats for 8/16 bits (RGB default: planar RGB)
  bool oldnames (default false): returns YV12/YV16/YV24 instead of YUV420P8/YUV422P8/YUV444P8
  clip sample_clip: when supported, its format is overridden by specified parameters (e.g. only change bits=10)

  Example#1: define YUV 444 P 10

    family = "YUV"
    bits = 10
    chroma = 444
    compat = false
    oldformat = false
    s = BuildPixelType(family, bits, chroma, compat, oldformat)
    BlankClip(width=320,height=200,length=len,pixel_type=s,color=$008080).Info()

  Example#2: Change only the bit depth of the format to 16

    newbits = 16
    c = last
    s = BuildPixelType(bits=newbits, sample_clip=c)
    BlankClip(width=320,height=200,length=len,pixel_type=s,color=$008080).Info()

- Source: move to c++17, 'if constexpr' requires. Use Visual Studio 2017 (or GCC 7?). CMakeLists.txt changed.
- Source: C api: AVSC_EXPORT to dllexport in capi.h for avisynth_c_plugin_init
- Source: C api: avs_is_same_colorspace VideoInfo parameters to const
- Project struct: changelog to git.
- Include current avisynth header files and def/exp file in installer, when SDK is chosen

20180328 r2664
--------------
-   Fix: YUY2 Sharpen overflow artifacts - e.g. Sharpen(0.6)
-   Fix: Levels: 32 bit float shift in luma
-   Fix: Merge sse2 for 10-14bits (regression)
-   Fix: AVX2 resizer possible access violation in extreme resizes (e.g. 600->20)
-   Fix: 32bit float PlanarRGB<->YUV conversion matrix
-   Fix: VfW: fix b64a output for OPT_Enable_b64a=true
-   Enhanced: VfW output P010 and P016 conversion to SSE2 (VfW output is used by VirtualDub for example)
-   Enhanced: ColorYUV: recalculate 8-16 bit LUT in GetFrame only when changed frame-by-frame (e.g. in autowhite)
-   Enhanced: ConvertBits 32->8 sse2/avx2 and 32->10..16 sse41/avx2 (8-15x speed)

Not included, preliminary for the near future:
-   Big change: 32 bit float YUV formats, U and V are now zero based.
    Internally YUV 32 bit float chroma center became 0.0 (the neutral value which is 128 in the 8-bit world)
    Like in VapourSynth or in avsresizer using z.lib image library.
    'Expr' changes are affecting built-in constants/operators when used in chroma plane of a 32bit clip.
    - 'cmin', 'cmax' return the zero-based shifted versions of the 16 and 240 (8 bit) values
    - For U and V planes, constant 'range_half' results in 0.0 instead of the old 0.5
    - 'scaleb' will also give zero-based result when found in an expression for chroma plane
      (e.g. for a 32 bit float clip the '128 scaleb' will result in 0.0 instead of 128/255 for U and V planes)
      But 'scalef' when the target or source of the constant conversion is 32bits, remains independent from the plane type.
    - 'range_max' is 0.5 for 32 bit float chroma
    - new constant 'range_min', which is -0.5 for 32 bit float chroma, (0 otherwise)

    Additional warning: when you move 32bit float U or V plane to Y using CombinePlane, you have to be sure
    that your filters do not rely on this new Y plane being in 0..1 range. Or else convert it by using Expr("x 0.5 +") to the 0..1 range
    Similarly: ExtractU and ExtractV will simply return the unaltered chroma planes, which are now zero-centered


20180302 r2636
--------------
-   Fix: Blur/Sharpen crashed when YUY2.width<8, RGB32.width<4, RGB64.width<2
-   ColorYUV: don't apply TV range gamma for opt="coring" when explicit "PC->TV" is given
-   ColorbarsHD: 32bit float properly zero (0.5)-centered chroma

20180301 r2632
--------------
  - Fix: IsInterleaved returned false for RGB48 and RGB64 (raffriff42)
  - Fix: SubTitle for Planar RGB/RGBA: wrong text colors (raffriff42)
  - Fix: Packed->Planar RGB conversion failed on SSE2-only computers (SSSE3 instruction used)
  - Enhanced: Blur, Sharpen
    AVX2 for 8-16 bit planar colorspaces (>1.35x speed on i7-7770)
    SSE2 for 32 bit float formats (>1.5x speed on i7-7770)
  - Fix: Resizers for 32 bit float rare random garbage on right pixels (simd code NaN issue)
  - Enhanced: Completely rewritten 16bit and float resizers, much faster (and not only with AVX2)
  - Enhanced: 8 bit resizers: AVX2 support
  - Enhanced: Speed up converting from RGB24/RGB48 to Planar RGB(A) - SSSE3, approx. doubled fps
  - New: ConvertFPS supports 10-32 bits, planar RGB(A), YUV(A)
  - New script function: int BitSetCount(int[, int, int, ...])
    Function accepts one or more integer parameters
    Returns the number of bits set to 1 in the number or the total number of '1' bits in the supplied integers.
  - Cherry-picking from StainlessS' great RT_xxxx collection/and raffriff42 utils
  - Modded script function: Hex(int , int "width"=0)
    - New "width" parameter
    - result is in uppercase
    Width is 0 to 8, the _minimum_ width of the returned string. (8 hex digit is the max of Avisynth32 bit integer)
    When width is 0 or not supplied then string length is a minimum needed.
    Function now returns hex string in uppercase, instead of lowercase.
    Example: Hex(255,4) returns "00FF".
  - Modded script function: HexValue(String, "pos"=1)
    - new pos parameter
    Returns an int conversion of the supplied hexadecimal string.
    Conversion will cease at the first non legal number base digit, without producing an error
    Added optional pos arg default=1, start position in string of the HexString, 1 denotes the string beginning.
    Will return 0 if error in 'pos' ie if pos is less than 1 or greater than string length.
  - Modded script function: ReplaceStr(String, String, String[, Boolean "sig"=false])
    - New parameter: sig for case insensitive search (Default false: exact search)
      The uppercase/lowercase rules come from the current active code page of the OS.
  - New script functions: TrimLeft, TrimRight, TrimAll for removing beginning/trailing whitespaces from a string.
    Whitespaces: Tab (9), space (32), nbsp (160)
  - New in ColorYUV:
    New parameter: bool f2c="false".
    When f2c=true, the function accepts the Tweak-like parameters for gain, gamma and contrast
    E.g. use 0/0.5/1.0/1.5/2.0/3.0 instead of -256/-128/0/128/256/512
  - New/Fixed in ColorYUV:
    Parameter "levels" accepts "TV". (can be "TV->PC", "PC->TV", "PC->TV.Y")
    Now gamma calculation is TV-range aware when either
    - levels is "TV->PC" or
    - coring = true or
    - levels is "TV" (new - no level conversion but gamma will know proper handling)
    Previously gamma was properly calculated only for PC range.
  - New in ColorYUV:
    32 bit float support.
    - 32 bit float uses the Expr filter (8-16 bits is LUT-based). The expression is dynamically assembled for each plane, internal precision is float.
    - One can specify bits=32 when showyuv=true -> test clip in YUV420PS format
    For 32 bit clips "loose min" and "loose_max" (omitting the extreme 1/256 population from dark and bright pixels) statistics are computed
    by splitting the 0..1 into 65536 uniform ranges.
 - Modded: remove "scale" parameter from ConvertBits.
   It was introduced at the very beginning of the 10+bit development, for 32bit float conversion - never used
 - Enhanced: VfW: exporting Y416 (YUV444P16) to SSE2.
 - 8-16 bit YUV chroma to 32 bit float: keep middle chroma level (e.g. 128 in 8 bits) at 0.5.
   Calculate chroma as (x-128)/255.0 + 0.5 and not x/255.0 (Note: 32 bit float chroma center will be 0.0 in the future)
 - New: Histogram parameter "keepsource"=true (raffriff42)
   keepsource = false returns only the Histogram w/o the original picture.
   Affects "classic", "levels" and "color", "color2", ignored (n/a) for the other modes
 - New: Histogram type "color" to accept 8-32bit input and "bits"=8,9,..12 display range
 - New: Histogram parameter "markers"=true
   When markers = false:
   For "classic": no "half" level line and no invalid luma zone coloring
   For "levels":  no "half" dotted line, no coloring (neither for YUV nor for RGB)
   Ignored for the others at the moment.

20171226 r2580
----------------
  - Fix (workaround): Merge: Visual Studio 2017 15.5.1/2 generated invalid AVX2 code
    The x86 path of Merge Average was crashing due to bad code generation in the 8 bit version. Seems that thought
    Visual Studio Team was proudly announcing optimizations in their compiler (15.5.x line), it had victims.
  - Fix: Temporalsoften 10-14 bits: an SSE 4.1 instruction was used for SSE2-only CPU-s (Illegal Instruction on Athlon XP)

20171219 r2574
----------------
  - Fix: MaskHS created inverse mask. Regression after r2173
  - Build: changed avisynth.h, strict C++ conformity with Visual Studio 2017 /permissive- flag
  - Installer (finally)
  - Expr:
    - new: Indexable source clip pixels by relative x,y positions like x[-1,1]
    - new functions: sin cos tan asin acos atan
    - new operator: % (modulo)
    - new: Variables: uppercase letters A..Z for storing and reuse temporary results, frequently used computations.
    - new: predefined expr variables 'frameno', 'time', 'width', 'height'
    - fix: jitasm code generation at specific circumstances

20171115 r2544
  - Expr: fix "scalef" for 10-16 bits
  - Expr optimization: eliminate ^1 +0 -0 *1 /1

20171114 r2542
  - New filter: Expr
    Ported from Vapoursynth, with a lot of additional tweaks
    e.g. AVX2, recognize constant fill, spatial absolute and relative coordinates as input, recognize plane copy,
         no GetFrame for unused clips, converts ^2, ^3, ^4 into faster multiplication,
         converts x^0.5 into sqrt(x), borrow specific syntax elements from masktools2 (scaling, operators - but not all of them) to have partial
         compatibility in widely used existing expression strings (see readme.txt)

    clip Expr(clip c[,clip c2, ...], string expr [, string expr2[, string expr3[, string expr4]]] [, string format]
        [, bool optSSE2][, bool optAVX2][, bool optSingleMode])

  Clip and Expr parameters are unnamed
  'format' overrides the output video format
  'optSSE2' to disable simd optimizations (use C code)
  'optAVX2' to disable AVX2 optimizations (use SSE2 code)
  'optSingleMode' default false, to generate simd instructions for one XMM/YMM wide data instead of two. Experimental.
     One simd cycle processes 8 pixels (SSE2) or 16 pixels (AVX2) at a time by using two XMM/YMM registers as working set.
     Very-very complex expressions would use too many XMM/YMM registers which are then "swapped" to memory slots, that can be slow.
     Using optSingleMode = true may result in using less registers with no need for swapping them to memory slots.

  Expr accepts 1 to 26 clips as inputs and up to four expression strings, an optional video format overrider, and some debug parameters.
  Output video format is inherited from the first clip, when no format override.
  All clips have to match their dimensions and plane subsamplings.

  Expressions are evaluated on each plane, Y, U, V (and A) or R, G, B (,A).
  When an expression string is not specified, the previous expression is used for that plane. Except for plane A (alpha) which is copied by default.
  When an expression is an empty string ("") then the relevant plane will be copied (if the output clip bit depth is similar).
  When an expression is a single clip reference letter ("x") and the source/target bit depth is similar, then the relevant plane will be copied.
  When an expression is constant, then the relevant plane will be filled with an optimized memory fill method.
  Expressions are written in Reverse Polish Notation (RPN).

  Expressions use 32 bit float precision internally

  For 8..16 bit formats output is rounded and clamped from the internal 32 bit float representation to valid 8, 10, ... 16 bits range.
  32 bit float output is not clamped at all.

  - Clips: letters x, y, z, a, ... w. x is the first clip parameter, y is the second one, etc.
  - Math: * / + -
  - Math constant: pi
  - Functions: min, max, sqrt, abs, neg, exp, log, pow ^ (synonyms: "pow" and "^")
  - Logical: > < = >= <= and or xor not == & | != (synonyms: "==" and "=", "&" and "and", "|" and "or")
  - Ternary operator: ?
  - Duplicate stack: dup, dupN (dup1, dup2, ...)
  - Swap stack elements: swap, swapN (swap1, swap2, ...)
  - Scale by bit shift: scaleb (operand is treated as being a number in 8 bit range unless i8..i16 or f32 is specified)

  - Scale by full scale stretch: scalef (operand is treated as being a number in 8 bit range unless i8..i16 or f32 is specified)

  - Bit-depth aware constants
    ymin, ymax (ymin_a .. ymin_z for individual clips) - the usual luma limits (16..235 or scaled equivalents)

    cmin, cmax (cmin_a .. cmin_z) - chroma limits (16..240 or scaled equivalents)

    range_half (range_half_a .. range_half_z) - half of the range, (128 or scaled equivalents)

    range_size, range_half, range_max (range_size_a .. range_size_z , etc..)

  - Keywords for modifying base bit depth for scaleb and scalef: i8, i10, i12, i14, i16, f32

  - Spatial input variables in expr syntax:
    sx, sy (absolute x and y coordinates, 0 to width-1 and 0 to height-1)
    sxr, syr (relative x and y coordinates, from 0 to 1.0)

  Additions and differences to VS r39 version:

  ------------------------------
--------------
  (similar features to the masktools mt_lut family syntax)

  Aliases:

    introduced "^", "==", "&", "|"
  New operator: != (not equal)

  Built-in constants

    ymin, ymax (ymin_a .. ymin_z for individual clips) - the usual luma limits (16..235 or scaled equivalents)

    cmin, cmax (cmin_a .. cmin_z) - chroma limits (16..240 or scaled equivalents)

    range_half (range_half_a .. range_half_z) - half of the range, (128 or scaled equivalents)

    range_size, range_half, range_max (range_size_a .. range_size_z , etc..)

  Autoscale helper functions (operand is treated as being a number in 8 bit range unless i8..i16 or f32 is specified)

    scaleb (scale by bit shift - mul or div by 2, 4, 6, 8...)

    scalef (scale by stretch full scale - mul or div by source_max/target_max

  Keywords for modifying base bit depth for scaleb and scalef
: i8, i10, i12, i14, i16, f32

  Built-in math constant

    pi

  Alpha plane handling
. When no separate expression is supplied for alpha, plane is copied instead of reusing last expression parameter.
  Proper clamping when storing 10, 12 or 14 bit outputs

  (Faster storing of results for 8 and 10-16 bit outputs, fixed in VS r40)
  16 pixels/cycle instead of 8 when avx2, with fallback to 8-pixel case on the right edge. Thus no need for 64 byte alignment for 32 bit float.
  (Load zeros for nonvisible pixels, when simd block size goes beyond image width, to prevent garbage input for simd calculation)


  Optimizations: x^0.5 is sqrt, ^1 +0 -0 *1 /1 to nothing, ^2, ^3, ^4 is done by faster and more precise multiplication
  Spatial input variables in expr syntax:
    sx, sy (absolute x and y coordinates, 0 to width-1 and 0 to height-1)
    sxr, syr (relative x and y coordinates, from 0 to 1.0)
  Optimize: recognize constant plane expression: use fast memset instead of generic simd process. Approx. 3-4x (32 bits) to 10-12x (8 bits) speedup
  Optimize: Recognize single clip letter in expression: use fast plane copy (BitBlt)
    (e.g. for 8-16 bits: instead of load-convert_to_float-clamp-convert_to_int-store). Approx. 1.4x (32 bits), 3x (16 bits), 8-9x (8 bits) speedup

  Optimize: do not call GetFrame for input clips that are not referenced or plane-copied

  Recognize constant expression: use fast memset instead of generic simd process. Approx. 3-4x (32 bits) to 10-12x (8 bits) speedup
    Example: Expr(clip,"128","128,"128")

  Differences from masktools 2.2.10
  --------------------------------
-
  Up to 26 clips are allowed (x,y,z,a,b,...w). Masktools handles only up to 4 clips with its mt_lut, my_lutxy, mt_lutxyz, mt_lutxyza

  Clips with different bit depths are allowed

  Works with 32 bit floats instead of 64 bit double internally

  Less functions (e.g. no bit shifts)

  No float clamping and float-to-8bit-and-back load/store autoscale magic

  Logical 'false' is 0 instead of -1

  The ymin, ymax, etc built-in constants can have a _X suffix, where X is the corresponding clip designator letter. E.g. cmax_z, range_half_x

  mt_lutspa-like functionality is available through "sx", "sy", "sxr", "syr"

  No y= u= v= parameters with negative values for filling plane with constant value, constant expressions are changed into optimized "fill" mode

  Sample:

  Average three clips:
  c = Expr(clip1, clip2, clip3, "x y + z + 3 /")
  using spatial feature:
  c = Expr(clip1, clip2, clip3, "sxr syr 1 sxr - 1 syr - * * * 4096 scaleb *", "", "")

  - Add: Levels: 32 bit float format support
  - Fix: RGB (full scale) conversion: 10-16 bits to 8 bits rounding issue; pic got darker in repeated 16<->8 bit conversion chain
  - Fix: ConvertToY: remove unnecessary clamp for Planar RGB 32 bit float
  - Fix: RGB ConvertToY when rec601, rec709 (limited range) matrix. Regression since r2266
  - Optimized: Faster RGB (full scale) 10-16 bits to 8 bits conversion when dithering
  - Other: Default frame alignment is 64 bytes (was: 32 bytes). (independently of AVX512 support)
  - Build:
    Built with Visual Studio 2017, v141_xp toolset
    Note that DLL will work When you have VS2015 Update 3 redistributable.

    Download Visual Studio 2017 Redistributable from here (replaces and compatible with VS2015 redist)

    X64:
    https://go.microsoft.com/fwlink/?LinkId=746572

    x86:
    https://go.microsoft.com/fwlink/?LinkId=746571

  - Experimental x64 builds for test (internal offsets from int to size_t)
    (later note: idea was dropped because of incompatibility; too many x64 plugins out there)
  - Source: avisynth_c.h (C interface header file) changed:
    Optional define SIZETMOD. Experimental. Offsets are size_t instead of int (x64 is different!)
    Fix: avs_get_row_size calls into avs_get_row_size_p, instead of direct field access
    Fix: avs_get_height calls into avs_get_row_size_p, instead of direct field access.

20170629 r2508
  - Fix TemporalSoften: threshold < 255 (probably since r1576)

20170608 r2506
  - Fix CombinePlanes: feeding YV16 or YV411 target with Y8 sources

20170603 r2504
  - fix XP support broken in r2502

20170602 r2502
  - fix: (Important!) MT_SERIALIZED mode did not always protect filters (regression since r2069)
    Such filters sometimes were called in a reentrant way (like being MT_NICE_FILTER), which
    possibly resulted in using their internal buffers parallel.
  - Fix: ImageWriter crash when no '.' in provided filename
  - Fix: Overlay: correct masked blend: keep exact clip1 or clip2 pixel values for mask extremes 255 or 0.
    Previously 0 became 1 for zero mask, similarly 255 changed into 254 for full transparency (255) mask
  - New: script functions: StrToUtf8, StrFromUtf8: Converting a 8 bit (Ansi) string to UTF8 and back.
  - New: PluginManager always throws error on finding wrong bitness DLL in the autoload directories
  - Modified: increased x64 default MemoryMax from 1GB to 4GB, but physicalRAM/4 is still limiting
  - Modified: allow conversions between RGB24/32/48/64 (8<->16 bits) w/o ConvertBits
  - Added VS2017 and v141_xp to CMakeList.txt

20170529 r2489
  - fix: memory leak in CAVIStreamSynth (e.g. feeding vdub)
  - fix: ConvertToY for RGB64 and RGB48

20170528 r2487
  - Blur, Sharpen 10-16 bits planar and RGB64: SSE2/SSE4 (2x-4x speed)
  - New script function: int GetProcessInfo([int type = 0])
    Without parameter or type==0 the current bitness of Avisynth DLL is returned (32 or 64)
    With type=1 the function can return a bit more detailed info:
    -1: error, can't establish
    0: 32 bit DLL on 32 bit OS
    1: 32 bit DLL on 64 bit OS (WoW64 process)
    2: 64 bit DLL
  - Fix: Blur width=16 (YV12 width=32)
  - Fix: Overlay Lighten: artifacts when base clip and overlay clip have different widths (regression since r2290)
  - Fix: YUY2 HorizontalReduceBy2 did nothing if target width was not mod4
  - ImageReader: 16 bit support; "pixel_type" parameter new formats "RGB48", "RGB64" and "Y16"
  - ImageWriter: 16 bit support; save RGB48, RGB64, Y16, planar RGB(A) 8 and 16 bit formats
    (note: greyscale through devIL can be corrupt with some formats, use png)
  - ImageWriter: flip greyscale images vertically (except "raw" format)
  - SubTitle: new parameter "font_filename" allows using non-installed fonts
  - (project can be compiled using gcc)
  - Allows opening unicode filenames through VfW interface (virtualdub, MPC-HC)
  - Script function Import: new parameter bool "utf8" to treat the filenames as UTF8 encoded
    (not the script text!)
  - SubTitle: new parameter bool "utf8" for drawing strings encoded in UTF8.
      Title="Cherry blossom "+CHR($E6)+CHR($A1)+CHR($9C)+CHR($E3)+CHR($81)+CHR($AE)+CHR($E8)+CHR($8A)+CHR($B1)
      SubTitle(Title,utf8=true)
  - New script functions: ScriptNameUtf8(), ScriptFileUtf8(), ScriptDirUtf8(),
    they return variables $ScriptNameUtf8$, $ScriptFileUtf8$ and $ScriptDirUtf8$ respectively

  Known issues:
  - Filters with MT_SERIALIZED sometimes can get called in a reentrant way
  - Runtime Script functions under MT


20170316 r2455
  - Fix: IsY() script function returned IsY8() (VideoInfo::IsY was not affected)
  - New: ConvertBits, dither=1 (Floyd-Steinberg): allow any dither_bits value between 0 and 8 (0=b/w)

20170310 r2440
  - Fix Merge for float formats
  - Fix error text formatting under wine (_vsnprintf_l issue)
  - Fix Regression: YUY2 UToY copied V instead of U, since August, 2016 (v2150)

  - faster Merge: float to sse2 (both weighted and average)
  - faster ordered dither to 8bit: SSE2 (10x speed)

  - ColorBars allows any 4:2:0, 4:4:4 formats, RGB64 and all planar RGB formats
  - ColorBarsHD accepts any 4:4:4 formats
  - Dithering: Floyd-Steinberg
    Use convertBits parameter dither=1: Floyd-Steinberg (was: dither=0 for ordered dither)
  - Dithering: parameter "dither_bits"
    For dithering to lower bit depths than the target clip format
    Usage: ConvertBits(x, dither=n [, dither_bits=y])
    - ordered dither: dither_bits 2, 4, 6, ... but maximum difference between target bitdepth and dither_bits is 8
    - Floyd-Steinberg: dither_bits 1, 2, 4, 6, ... up to target bitdepth - 2
    (Avisynth+ low bitdepth, Windows 3.1 16 bit feeling I was astonished that dither_bits=6 still resulted in a quite usable image)
  - Dithering is allowed from 10-16 -> 10-16 bits (was: only 8 bit targets)
  - Dithering is allowed while keeping original bit-depth. clip10 = clip10.ConvertBits(10, dither=0, dither_bits=8)
    (you still cannot dither from 8 or 32 bit source)
  - ConditionalFilter syntax extension like Gavino's GConditional: no "=" "true" needed
  - Revert: don't give error for interlaced=true for non 4:2:0 sources (compatibility, YATTA)
  - CombinePlanes: silently autoconvert packed RGB/YUY2 inputs to planar
  - ConvertBits: show error message on YV411 conversion attempt: 8 bit only
  - ConvertBits: Don't give error message if dither=-1 (no dithering) is given for currently non-ditherable target formats
  - Script function: IsVideoFloat. returns True if clip format is 32 bit float. For convenience, same as BitsPerComponent()==32
  - ConvertToDoubleWidth and ConvertFromDoubleWidth: RGB24<->RGB48, RGB32<->RGB64
  - New MT mode: MT_SPECIAL_MT. Specify it for MP_Pipeline like filters, even if no Prefetch is used (MP_Pipeline issue, 2 fps instead of 20)


20170202 r2420
  - CombinePlanes:
    When there is only one input clip, zero-cost BitBlt-less subframes are used, which is much faster.

    e.g.: casting YUV to RGB, shuffle RGBA to ABGR, U to Y, etc..
    Target planes that are not specified, preserve their content.

    Examples:
    combineplanes(clipRGBP, planes="RGB",source_planes="BGR") # swap R and B
    combineplanes(clipYUV, planes="GBRA",source_planes="YUVA",pixel_type="RGBAP8") # cast YUVA to planar RGBA
    combineplanes(clipYUV, planes="Y",source_planes="U",pixel_type="Y8") # extract U

  - fix: SubframePlanarA (available in IScriptEnvironment2)
  - faster: Difference-type conditional functions: Simd for 10-16 bits
  - Fix: MinMax-type conditional functions (min, max, median): return float value for float clips
  - ConvertToPlanarRGB(A):
    PlanarRGB <-> PlanarRGBA is now allowed
  - ConvertToPlanarRGB(A):
    YUY2 source is now allowed (through automatic ConvertToRGB proxy)
  - faster: RemoveAlphaPlane (subframe instead of BitBlt copy)
  - Overlay: "Blend" native greyscale mode: process y plane only w/o conversion
  - Overlay: automatic use444=false for "blend"/"luma"/"chroma"
    for inputs: 420/422/444 and any RGB, lossless Planar RGB intermediate for PackedRGB
    Overlay/mask auto-follows input clip format.
    For compatibility: when greymask=true (default) and mask is RGB then mask source is the B channel
  - faster: RGB48->RGB64 SSSE3 (1,6x), RGB64->RGB48 SSSE3 (1.5x speed)
  - faster: RGB24,RGB48->PlanarRGB: uses RGB32/64 intermediate clip
  - Histogram "levels": allow RGB24/32/48/64 input.
    Display R, G and B channels instead of Y, U and V
    Reminder 1: "levels" for Planar RGB was working already
    Reminder 2: Histogram "levels" and "Classic" allows bits=xx parameter, xx=8..12
                If "bits" is specified then Histogram is drawn with 9..12 bits precision. Get a wide monitor though :)
  - ConvertBits: new parameters, partially for the future.
    bool fulls, bool fulld

    For YUV and greyscale clips the bit-depth conversion uses simple bit-shifts by default.
    YUV default is fulls=false

    RGB is converted as full-stretch (e.g. 0..255->0..65535)
    RGB default is fulls=true

    If fulld is not specified, it takes the value of fulls.
    Use case: override greyscale conversion to fullscale instead of bit-shifts

    Note 1: conversion from and to float is always full-scale
    Note 2: alpha plane is always treated as full scale
    Note 3: At the moment you cannot specify fulld to be different from fulls.


20170119 r2397
  - TemporalSoften: Planar RGB support
  - TemporalSoften: much faster average mode (thres=255)
    radius=1 +70%, radius=2 +45%,
    16bit: generally 7-8x speed (SSE2/4 instead of C)
  - SeparateColumns: 10-16bit,float,RGB48/64
  - WeaveColumns: 10-16bit,float,RGB48/64,PlanarRGB(A)
  - AddAlphaPlane: fix function parameter type list, clip type did not work
  - Internals: add SubframePlanarA to IScriptEnvirontment2 for frames with alpha plane
    General note: unlike IScriptEnvironment (that is rock solid for the time beeing), IScriptEnvironment2 is still not final.
    It is used within Avisynth+ core, but is also published in avisynth.h.
    It contains avs+ specific functions, that could not be stuffed into IScriptEnvironment without killing compatibility.
    Although it changes rarely, your plugin may not work with Avisynth+ versions after a change

  - SwapUV: YUVA support
  - ConvertToRGB32/64: copy alpha from YUVA
  - SeparateRows,SeparateFields: PlanarRGB(A),YUVA support
  - WeaveRows: PlanarRGB(A), YUVA
  - Weave (fields,frames): YUVA,PlanarRGB(A)
  - Crop: Fast crop possible for frames with alpha plane (subframe)
  - AddBorders missing l/r/top/bottom vs. subsampling check for YUVA
  - Fix: YUVA->PlanarRGBA and YUVA42x->444 missing alpha plane copy
  - YUV444->RGB48/64: fast intermediate PlanarRGB(A) then RGB48/64 (not C path)
  - RGB48/64->YUV4xx target: Planar RGB intermediate (instead of C, 10x faster)

20170111 r2380
  - Overlay: Merge the source of Chroma and Luma modes into Blend mode
             Modes Blend,Luma and Chroma now support all bit depths and 444 conversionless (use444=false) mode
  - Overlay: fix SSE2 Blend for mask+opacity for 10-16 bits
  - VfW: (vdubmod14 VfW test)
    Fix: YUV444P16 or YUVA444P16 to fourcc Y416
         if alpha channel is present, it will we copied, else filled with FFFF
    Fix: VDubPlanarHack is checked only for 8 bit YUV planar sources
20170110 r2372  (vdubmod14 VfW test)
  - New: SSE2/SSE4 for 10-16 bit <-> 10-16 bit Planar RGB (and Alpha plane) full scale conversions
    (needed for automatic planar RGB -> packed RGB VfW conversions)
  - VfW:
    Fixed: Y3[10][10],Y3[10][16] fourcc's byte order
    New: Planar RGB(A) (MagicYUV)
         10,12,14,16 bits: G3[0][10], G4[0][10], G3[0][12], G4[0][12], G3[0][14], G4[0][14], G3[0][16], G4[0][16]
    New: YUV444P16 to fourcc Y416
    New: Automatic conversion of 12, 14 and float YUV formats to 16 bit for 4:2:0 and 4:2:2
         Note: OPT_Enable_Y3_10_16 is still valid as if format was originally 16 bits
    New: Automatic conversion of 10, 12, 14 and float YUV formats to 16 bit for 4:4:4
    New: Conversion of 10, 12, 14 and float planar RGB formats to RGB64
         when global Avisynth variable Enable_PlanarToPackedRGB is true
    New: Conversion of 8 bit planar RGB formats to RGB24
         when global Avisynth variable Enable_PlanarToPackedRGB is true
    New: Conversion of 8 bit planar RGBA formats to RGB32
         when global Avisynth variable Enable_PlanarToPackedRGB is true

    Note: use OPT_VDubPlanarHack=true for YV16 and YV24 for old VirtualDub

    Supported formats:
    BRA[64],b64a,BGR[48],P010,P016,P210,P216,Y3[10][10],Y3[10][16],v210,Y416
    G3[0][10], G4[0][10], G3[0][12], G4[0][12], G3[0][14], G4[0][14], G3[0][16], G4[0][16]

    Default format FourCCs:
    Avisynth+ will report these FourCC-s, override them with defining OPT_xxx global variables
    RGB64: BRA[64]
    RGB48: BGR[48]
    YUV420P10: P010
    YUV420P16: P016
    YUV422P10: P210
    YUV422P16: P216
    YUV444P16 and YUVA444P16: Y416
    Planar RGB  10,12,14,16 bits: G3[0][10], G3[0][12], G3[0][14], G3[0][16]
    Planar RGBA 10,12,14,16 bits: G4[0][10], G4[0][12], G4[0][14], G4[0][16]

    Global variables to override default formats:
    Put them at the beginning of avs script.
    OPT_Enable_V210 = true --> v210 for YUV422P10
    OPT_Enable_Y3_10_10 = true --> Y3[10][10] for YUV422P10
    OPT_Enable_Y3_10_16 = true --> Y3[10][16] for YUV422P16
    OPT_Enable_b64a = true --> b64a for RGB64
    Enable_PlanarToPackedRGB = true --> RGBP8->RGB24, RGBAP8->RGB32, all other bit depths to RGB64

20170109 r2367dev
  - VfW: BRA[64],b64a,BGR[48],P010,P016,P210,P216,Y3[10][10],Y3[10][16],v210
    experimental!
    Default format FourCCs:
    RGB64: BRA[64]
    RGB48: BGR[48]
    YUV420P10: P010
    YUV420P16: P016
    YUV422P10: P210
    YUV422P16: P216
    Global variables to override default formats:
    OPT_Enable_V210 = true --> v210 for YUV422P10
    OPT_Enable_Y3_10_10 = true --> Y3[10][10] for YUV422P10
    OPT_Enable_Y3_10_16 = true --> Y3[10][16] for YUV422P16
    OPT_Enable_b64a = true --> b64a for RGB64
  - Overlay: blend for float format
  - Overlay: blend: SSE4 for 10-16 bit, SSE2 for float
  - AddAlphaPlane: also accepts clip with Y-only or alpha (YUVA/PRGBA/RGB32/64) for alpha source
    (was: optional int/float mask value)

20170104 r2359dev
  - Overlay:
    new parameter: bool use444 (default true for compatibility)

    Parameter is valid only for "blend" at the moment

    When set to false, and base clip/overlay clip is 420/422/Planar RGB, the overlay core
    does not convert to and back from YV24 (4:4:4 in general)

    mask can be either greyscale or can be any planar YUV when greymask=true (default)

    Works for Planar RGB, so blending is basically lossless for this format (no YUV conversion)

    todo: support for other modes, convert packed RGB to planar RGB internally instead of YUV
  - Overlay:
    Add fast 4:2:0<->4:4:4 conversion, e.g. YV16<->YV24 (only fast YUY2 and YV12 existed so far)
    instead of invoking generic core conversion
  - Overlay:
    10-16bit SSE2/SSE4 for 420/422<->444 conversions
  - Info() made a bit more compact.
    Bit depth info moved after color space info
    Does not display pre-SSE2 CPU flags when at least AVX is available
    Display AVX512 flags in separate line (would be too long)

    Reminder: Info() now has more parameters than is classic Avisynth:
      Info(): c[font]s[size]f[text_color]i[halo_color]i
    Added font (default Courier New), size (default 18), text_color and halo_color parameters, similar to (but less than) e.g. in ShowFrameNumber.

  - new CPU feature constants (see cpuid.h and avisynth_c.h)
    Detect FMA4 and AVX512F,DQ,PF,ER,CD,BW,VL,IFMA,VBMI
  - new script function:
    string ReplaceStr(string s, string pattern, string replacement)
    Function is case sensitive, parameters are unnamed
  - new script function
    int NumComponents(clip)
    returns 1 for grayscale, 3 for YUVxxx, YUY2, planar RGB or RGB24/RGB48, 4 for YUVAxxx, Planar RGBA or RGB32/64
  - new script function:
    bool HasAlpha(clip)
    returns true when clip is YUVA, Planar RGBA, or packed RGB32 or RGB64

20161222 r2347dev
  - CombinePlanes addition: setting target to default RGBP(A)/YUV(A), when inputs are greyscale and no source planes are given
    Decision is made by the target plane characters, if they are like R,G,B then target video format will be planar RGB
    Same logic applies for YUV.
    Example:
    Y1, Y2 and Y3 are greyscale clips
    Old, still valid: combineplanes(Y1, Y2, Y3, planes="RGB", source_planes="YYY", pixel_type="RGBP8")
    New:              combineplanes(Y1, Y2, Y3, planes="RGB") # result: Planar RGB
  - Fix: ScriptClip would show garbage text when internal exception occurs instead of the error message

20161211 r2343dev
  - Overlay: use y offset when greymask=true (fix)
  - Fix DV chroma positioning (UV swapped), interlaced parameter check for 4:2:0
    (fix by IanB in classic Avisynth)
  - BitBlt in 32 bit Avisynth:
    for processors with AVX or better ignore tricky isse memcpy replacement, trust in memcpy (test)
    (x64 is O.K., it always used memcpy)
  - Merge: use stream_load for AVX2
  - VDubFilter.dll:
    convert 'd' double and 'l' long typed parameters to 'f' float and 'i' int for poor AviSynth
    thus allowing the usage of such virtualdub filters
  - remove script array (new AVSValue schema) feature, cannot make it compatible with Invoke from v2.5 plugins
    until I figure out a workaround or such plugins would slowly distinct.

20161208 r2337dev
  - [feature temporarily removed, script arrays are incompatible until 2.5 plugins are supported]
    C interface array compatibility vol#2 (zero size arrays)
    (new AVSValue schema problem)
  - Merge, MergeChroma, MergeLuma: AVX2 (planar)
  - Possibly a bit faster text overlay

20161207 r2333dev
  - Overlay fix

20161206 r2331dev
  - YUY2 PlaneToY finally works
  - C interface compatible array-type AVSValue handling (new AVSValue schema problem)

20161205 r2327dev
  - [feature temporarily removed, script arrays are incompatible until 2.5 plugins are supported]
    BlankClip parameter "colors" accepts exact color values to use
    Color order: Y,U,V,A or R,G,B(,A)
    These color values are used as-is, not scaled or converted in any way.
    Reason: old colors parameter is int (32 bit) cannot hold three or four 16 bit or float values
    Example: BlankClip(width=1920,height=1080,length=1000,pixel_type="RGB64", colors=[64000,32768,1231,65535])
  - ExtractY, PlaneToY("Y") accepts YUY2 clip
  - ExtractR, ExtractG, ExtractB, ExtractA,
    and
    PlaneToY("R"), PlaneToY("G"), PlaneToY("B"), PlaneToY("A")
    functions are accepting packed RGB input (RGB24/32/48/64)
    They are converted to planar RGB on-the-fly before plane extraction
  - Histogram "levels" works from Planar RGB.
    Color legends show R, G and B.
    bits=8..12 parameter is still available for finer ultra-wide histogram display

20161201 r2322dev
  - [feature temporarily removed, script arrays are incompatible until 2.5 plugins are supported]
    constant script arrays
    (note: feature was temporarily removed in r2443)
    array_variable = [[1,2,3],[4,5,8],"hello"]
    dictionary = [["one",1],["two",2]]
    empty = []
    subarray = array_variable[0]
    val = subarray[2]
    val2 = array_variable[1,3]
    str = array_variable[2]
    n = ArraySize(array_variable) #3
    n2 = ArraySize(empty) #0
    val3 = dictionary["two"]
  - arrays as filter parameters (named and unnamed):
    new 'a' type or use '.' (any) and check AVSValue IsArray()
    todo: maybe .+ or *+ syntax?
    (note: feature was temporarily removed in r2443)
  - Planar RGB <-> YUV: SSE2 (SSE4)
  - Planar RGB <-> Packed RGB32/64: SSE2

20161120:
  make PlanarRGB TurnLeft, TurnRight work again.
  (stricter check in PlaneToY)

20161119
  Fix: PlaneToY("Y")

20161116

  Replaced AToY8, GToY8, BToY8, RToY8
  We have ExtractX, (X = R,G,B,Y,U,V,A) instead.
  That Y8 ending was too confusing.
  See new test build

20161110 Avisynth plus additions
New functions

  AToY8 , same as PlaneToY("A") for planar RGBA or YUVA
  RToY8 , same as PlaneToY("R") for planar RGB
  GToY8 , same as PlaneToY("G") for planar RGB
  BToY8 , same as PlaneToY("B") for planar RGB

  They work the same way as UToY8 and VToY8 and ConvertToY did.
  They convert to greyscale keeping the original bit-depth, not only 8 bit!
  Y8 naming was kept, because UToY and VToY already existed.

Extended function
  old: YToUV(clip clipU, clip clipV [, clip clipY ] )
  new: YToUV(clip clipU, clip clipV [, clip clipY [, clip clipA] ] )

  YToUV accepts optional alpha clip after Y clip

  Example
    U = source.UToY8()
    V = source.VToY8()
    Y = source.ConvertToY()
    A = source.AddAlphaPlane(128).AToY8()
    # swaps V, U and A, Y
    YToUV(V,U,A,Y).Histogram("levels").Info().RemoveAlphaPlane()

New function
  CombinePlanes(clip1 [,clip2, clip3, clip4], string planes [, string source_planes, string pixel_type, string sample_clip])

  Combines planes of source clip(s) into a target clip

  If sample_clip is given, target clip properties are copied from that clip
  If no sample_clip is provided, then clip1 provides the template for target clip
  An optional pixel_type string (e.g."YV24", "YUV420PS", "RGBP8") can override the base video format.

  If the source clip count is less than the given planes defined, then the last available clip is
  used as a source.

  string planes
    the target plane order (e.g. "YVU", "YYY", "RGB")
    missing target planes will be undefined in the target

  string source_planes (optional)
    the source plane order, defaulting to "YUVA" or "RGBA" depending on the video format

  Examples#1
    #combine greyscale clips into YUVA clip
    U8 = source.UToY8()
    V8 = source.VToY8()
    Y8 = source.ConvertToY()
    A8 = source.AddAlphaPlane(128).AToY8()
    CombinePlanes(Y8, U8, V8, A8, planes="YUVA", source_planes="YYYY", sample_clip=source) #pixel_type="YUV444P8"

  Examples#2
    # Copy planes between planar RGB(A) and YUV(A) without any conversion
    # yuv 4:4:4 <-> planar rgb
    source = last.ConvertBits(32) # 4:4:4
    cast_to_planarrgb = CombinePlanes(source, planes="RGB", source_planes="YUV", pixel_type="RGBPS")
    # get back a clip identical with "source"
    cast_to_yuv = CombinePlanes(cast_to_planarrgb, planes="YUV", source_planes="RGB", pixel_type="YUV444PS")

  Examples#3
    #create a black and white planar RGB clip using Y channel
    #source is a YUV clip
    grey = CombinePlanes(source, planes="RGB", source_planes="YYY", pixel_type="RGBP8")

  Examples#4
    #copy luma from one clip, U and V from another
    #source is the template
    #sourceY is a Y or YUV clip
    #sourceUV is a YUV clip
    grey = CombinePlanes(sourceY, sourceUV, planes="YUV", source_planes="YUV", sample_clip = source)

  Remark:
    When there is only one input clip, zero-cost BitBlt-less subframes are used, which is much faster.

    e.g.: casting YUV to RGB, shuffle RGBA to ABGR, U to Y, etc..
    Target planes that are not specified, preserve their content.

    Examples:
    combineplanes(clipRGBP, planes="RGB",source_planes="BGR") # swap R and B
    combineplanes(clipYUV, planes="GBRA",source_planes="YUVA",pixel_type="RGBAP8") # cast YUVA to planar RGBA
    combineplanes(clipYUV, planes="Y",source_planes="U",pixel_type="Y8") # extract U


Earlier (pre v2294) modifications and informations on behaviour of existing filter
----------------------------------------------------------------------------------
[ColorSpaceNameToPixelType]
New script function: ColorSpaceNameToPixelType()
Parameter: video colorspace string
Returns: Integer

Returns a VideoInfo::pixel_type integer from a valid colorspace string

In Avisynth+ we have way too many pixel_type's now, this function can be useful for plugins for parsing a target colorspace string parameter.

Earlier I made this function available from within avisynth core, as I made one function from the previous 3-4 different places where colorspace name parameters were parsed in a copy-paste code.

In Avisynth the existing PixelType script function returns the pixeltype name of the current clip.
This function reverses this.

It has the advantage that it returns the same (for example) YV24 constant from "YV24" or "YUV444" or "Yuv444p8", so it recognizes some possible naming variants.

csp_name = "YUV422P8"
csp_name2 = "YV16"
SubTitle("PixelType value of " + csp_name + " = " + String(ColorSpaceNameToPixelType(csp_name))\
+ " and " + csp_name2 + " = " + String(ColorSpaceNameToPixelType(csp_name2)) )

[New conditional functions]

Conditional runtime functions have 10-16 bit/float support for YUV, PlanarRGB and 16 bit packed RGB formats.

Since RGB is also available as a planar colorspace, the plane statistics functions logically were expanded.

New functions
• AverageR, AverageG AverageB like AverageLuma
• RDifference, GDifference, BDifference like LumaDifference(clip1, clip2)
• RDifferenceFromPrevious, GDifferenceFromPrevious, BDifferenceFromPrevious
• RDifferenceToNext, GDifferenceToNext, BDifferenceToNext
• RPlaneMin, GPlaneMin BPlaneMin like YPlaneMin(clip [, float threshold = 0, int offset = 0])
• RPlaneMax, GPlaneMax BPlaneMax like YPlaneMax(clip [, float threshold = 0, int offset = 0])
• RPlaneMinMaxDifference, GPlaneMinMaxDifference BPlaneMinMaxDifference like YPlaneMinMaxDifference(clip [, float threshold = 0, int offset = 0])
• RPlaneMedian, GPlaneMedian, BPlaneMedian like YPlaneMedian(clip [, int offset = 0])

For float colorspaces the Min, Max, MinMaxDifference and Median functions populate pixel counts for the internal statistics at a 16 bit resolution internally.

[Tweak]
See original doc: http://avisynth.nl/index.php/Tweak
The original 8 bit tweak worked with internal LUT both for luma and chroma conversion.
Chroma LUT requires 2D LUT table, thus only implemented for 10 bit clips for memory reasons.
Luma LUT is working at 16 bits (1D table)

Above these limits the calculations are realtime, and done pixel by pixel.
You can use a new parameter to force ignoring LUT usage (calculate each pixel on-the-fly)
For this purpose use realcalc=true.

[MaskHS]
Works for 10-16bit,float.

MaskHS uses LUT for 10/12 bits. Above this (no memory for fast LUTs) the calculation is done realtime for each.
To override LUT for 10-12 bits use new parameter realcalc=true

[ColorKeyMask]:
Works for RGB64, Planar RGBA 8-16,float.
ColorKeyMask color and tolerance parameters are the same as for 8 bit RGB32.
Internally they are automatically scaled to the current bit-depth

[ResetMask]
New extension.
Accepts parameter (Mask=xxx) which is used for setting the alpha plane for a given value.
Default value for Mask is 255 for RGB32, 65535 for RGB64 and full 16 bit, 1.0 for float.
For 10-12-14 bit it is set to 1023, 4095 and 16383 respectively.

Parameter type is float, it can be applied to the alpha plane of a float-type YUVA or Planar RGBA clip.

[Layer]
Layer() now works for RGB64.
Original documentation: http://avisynth.nl/index.php/Layer

By avisynth documentation: for full strength Level=257 (default) should be given.
For RGB64 this magic number is Level=65537 (this is the default when RGB64 is used)

Sample:
lsmashvideosource("test.mp4", format="YUV420P8")
x=last
x = x.Spline16Resize(800,250).ColorYUV(levels="TV->PC")
x = x.ConvertToRGB32()

transparency0_255 = 128 # ResetMask's new parameter. Also helps testing :)
x2 = ColorBars().ConvertToRGB32().ResetMask(transparency0_255)

x_64 = x.ConvertToRGB32().ConvertBits(16)
x2_64 = ColorBars().ConvertToRGB32().ConvertBits(16).ResetMask(transparency0_255 / 255.0 * 65535.0 )

#For pixel-wise transparency information the alpha channel of an RGB32 overlay_clip is used as a mask.

op = "darken" # subtract lighten darken mul fast
level=257         # 0..257
level64=65537     # 0..65537
threshold=128                   # 0..255   Changes the transition point of op = "darken", "lighten."
threshold64=threshold*65535/255 # 0..65535 Changes the transition point of op = "darken", "lighten."
use_chroma = true
rgb32=Layer(x,x2,op=op,level=level,x=0,y=0,threshold=threshold,use_chroma=use_chroma )
rgb64=Layer(x_64,x2_64,op=op,level=level64,x=0,y=0,threshold=threshold64,use_chroma=use_chroma ).ConvertBits(8)
StackVertical(rgb32, rgb64)

[Levels]
Levels: 10-16 bit support for YUV(A), PlanarRGB(A), 16 bits for RGB48/64
No float support yet

Level values are not scaled, they are accepted as-is for 8+ bit depths

Test scripts for Levels
# Gamma, ranges (YUV):
x=ConvertToYUV420()
dither=true
coring=true
gamma=2.2
output_low = 55
output_high = 198
clip8 = x.Levels(0, gamma, 255, output_low, output_high , dither=dither, coring=coring)
clip10 = x.ConvertBits(10).Levels(0,gamma,1023,output_low *4,(output_high +1)*4 - 1, dither=dither, coring=coring)
clip16 = x.ConvertBits(16).Levels(0,gamma,65535,output_low *256,(output_high+1) *256 -1,dither=dither, coring=coring)
stackvertical(clip8.Histogram("levels"), clip10.ConvertBits(8).Histogram("levels"), Clip16.ConvertBits(8).Histogram("levels"))

# packed RGB 32/64
xx = ConvertToRGB32()
dither=false
coring=false
gamma=1.4
clip8 = xx.Levels(0, gamma, 255, 0, 255, dither=dither, coring=coring)
clip16 = xx.ConvertBits(16).Levels(0,gamma,65535,0,65535,dither=dither, coring=coring)
stackvertical(clip8.ConvertToYUV444().Histogram("levels"), Clip16.ConvertBits(8).ConvertToYUV444().Histogram("levels"))

[ColorYUV]
Now it works for 10-16 bit clips

• Slightly modified "demo" mode when using ColorYUV(showyuv=true)

#old: draws YV12 with 16-239 U/V image (448x448)
#new: draws YV12 with 16-240 U/V image (450x450)

• New options for "demo" mode when using ColorYUV(showyuv=true)
New parameter: bool showyuv_fullrange.
Description: Draws YV12 with 0-255 U/V image (512x512)
Usage: ColorYUV(showyuv=true, showyuv_fullrange=true)

New parameter: bits=10,12,14,16
Result clip is the given bit depth for YUV420Pxx format.
As image size is limited (for 10 bits the range 64-963 requires big image size), color resolution is 10 bits maximum.
#This sample draws YUV420P10 with 64-963 U/V image
ColorYUV(showyuv=true, bits=10).Info()

Luma steps are 16-235-16../0-255-0.. up to 0-65535-0... when bits=16

• Additional infos for ColorYUV

- Fixed an uninitialized internal variable regarding pc<->tv conversion,
  resulting in clips sometimes were expanding to pc range when it wasn't asked.
- No parameter scaling needed for high bit depth clips.
  For 8+ bit clips parameter ranges are the same as for the 8 bit clips.
  They will be scaled properly for 10-16 bitdepths.
  e.g. off_u=-20 will be converted to -204 for 10 bits, -20256 for 16 bits
- ColorYUV uses 8-10-12-14-16 bit lut.
- ColorYUV is not available for 32 bit (float) clips at the moment

[Other things you may have not known]
Source filters are automatically detected, specifying MT_SERIALIZED is not necessary for them.

[Known issues/things]
GRunT in MT modes (Avs+ specific)
[done: v2502] Overlay blend with fully transparent mask is incorrect, overlaying pixel=0 becomes 1, overlaying pixel=255 becomes 254.
[done: v2676-] Float-type clips: chroma should be zero based: +/-0.5 instead of 0..1
