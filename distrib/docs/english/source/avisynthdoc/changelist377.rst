Changes from 3.7.6 to 3.7.7
---------------------------

TL;DR
~~~~~
The most important changes since 3.7.6; details in the sections below.

- Expr, new JIT code: NEON on aarch64 (Linux, Windows on ARM64, macOS) instead of the C interpreter, 4-9x faster for
  simple expressions and 12-35x for relative pixel kernels (Raspberry Pi 5), the math functions give exactly the
  x86 AVX2 results; 
- Expr, new JIT code: AVX-512 (zmm) on x64 AVX-512 CPUs, 1.6-2.3x faster than AVX2.
- ConvertToRGB32 and ConvertToRGB24 from 8-16 bit planar YUV: one filter instead of three, the same output. RGB32 is
  about 2-6x quicker with AVX2, AVX-512 or NEON: previewers and players convert every shown frame with it.
- Audio filters no longer serialize ``Prefetch`` (``MT_NICE_FILTER`` with a ``GetAudio`` lock instead of
  ``MT_SERIALIZED``): ResampleAudio, Normalize, GetChannel, ConvertToMono, MergeChannels, MixAudio,
  EnsureVBRMP3Sync (regression of 3.7.3), SSRC, SuperEQ, TimeStretch, and ChangeFPS, WriteFile, Compare: 4-6x
  quicker after a ``Prefetch(8)`` video chain. SSRC, SuperEQ and TimeStretch serve a second reader (an audio
  visualizer under ``Prefetch``) from a 4 second output history, without a restart.
- Audio correctness: SSRC no longer leaks memory on seeking (existed since 2003); SSRC and SuperEQ give the same
  audio after a seek as a sequential read, SuperEQ and TimeStretch also with two readers; Loop, SelectRangeEvery
  and Dissolve audio follow the video for any request size (29.97 fps at 48000 Hz); ``Tone()`` no longer depends on
  the request size; crashes or wrong samples with two threads reading audio (audio cache, sample type
  conversions) fixed.
- Frame cache and Prefetch: AvsPmod bookmarks are cached again but even better (regression of 3.7.6), stepping back after playing
  no longer eats memory (#379), Prefetch follows any constant step (SelectEven, playing backward), random seeking is quicker,
  two filters reading one source a few frames apart (ScriptClip switching between a TDecimate and a ChangeFPS branch)
  are cached again (regression of 3.7.6); Subtitle and Text on 4:2:0/4:2:2 no longer copy the frame (3.7.6 regression);
  a clip made while another host thread draws a frame (AvsPmod Fast Clip) gets its caches (refresh froze for minutes).
- Non-ASCII names on a non-UTF-8 code page work again: autoload of ``.avsi`` files (#462), ``LoadPlugin`` from a
  folder like ``C:\Videók\`` (regressions of 3.7.6); ``ScriptDir``/``ScriptName`` were cut on CJK and UTF-8 code pages.
- Crash fixes: conversions to 32 bit float (AVX2) on narrow clips, closing a script with ``Prefetch``, YUVA to RGB on
  aarch64, ``LoadPlugin("")``, Histogram ``audiolevels``, TimeStretch with 17-32 audio channels, arrays past 32767
  elements, and more.
- Output changes (by design): chroma mask kernels of Overlay, Layer, Subtitle and Text on subsampled formats;
  32 bit float limited range levels and rounding now match ConvertBits; YUV <-> RGB to float is always calculated in float.
- Same output on every CPU: several C vs SIMD vs NEON differences and random (unset) planes fixed.
- NaN or infinite float parameters of the built-in filters are an error now.
- New: ``_Range`` frame property (H.273 numbers, ``_ColorRange`` is its alias), ``AudioStats``, ``ListAutoloadedFunctions``.
- New: indexed assignment of array elements, ``a[i] = v``, ``d["key"] = v``, ``a[] = v`` (append); reading ``a[i]`` and
  ``a = ArraySet(a, ...)`` no longer copy the whole array: a read or set on 10 / 100 / 1000 elements took
  5-6 / 14-20 / 95-157 µs, now 0.2 µs; ``ArraySize(a)`` copies nothing, ``a = ArraySort(a)`` sorts in place;
  an array passed to a script function is copied once (before: 13 times), to a built-in or plugin function twice
  (before: 9 times); arrays can have more than 32767 elements.
- New: UTF-8 scripts with BOM: ``Import`` and ``Eval`` accept them, and their file names and texts are taken as UTF-8
  without ``utf8=true``. See :ref:`script encoding <syntax-script-encoding>`.
- Plugin authors: Linux/macOS core exports only the C API now, use ``AVS_PLUGIN_EXPORT`` with ``-fvisibility=hidden``;
  the C API loader moved from the installed headers to the ``FilterSDK/c_loader`` samples. Arrays of more than 32767
  elements: C plugins read them with the API functions (``avs_get_array_size``...), not the struct fields.
  Interface 15: 16 bit float (half) pixel formats in the API (``CS_YUV420PH``..., ``IsFloat16``, ``IsFloatSample``).
  The Neo interface (``INeoEnv``, ``PNeoEnv``, used only by the unofficial CUDA plugins) moved out of
  ``avisynth.h`` into the core (``core/NeoEnvironment.h``); built plugins are not affected.
- New: 16 bit float (half) formats: ``BlankClip(pixel_type="YUV420PH")``, ``BuildPixelType(bits=16.0)``,
  ``IsFloat16``, ``IsFloatSample``, ``ConvertBits(16.0)`` and the ``ConvertToXXX`` conversions (to and from 16 bit
  float); every built-in filter takes them (the 32 bit float result, rounded once). Plugins get them as they are.
- Windows packages: the default build is for Windows 10 and later, Windows 7 has its own ``_win7`` installer; the XP
  installer installs its VC++ redistributable now (it never did); no ``DevIL.dll`` in the system folder any more;
  every x86/x64 installer also comes without the bundled VC++ redistributable (``_no_vcredist``).

Additions, changes
~~~~~~~~~~~~~~~~~~
- YUV <-> RGB conversions: two-part ``matrix`` string, source => target, with the range of both sides:
  ``ConvertToRGB32("709:f=>rgb:l")``, ``ConvertToYUV444(matrix="rgb:l=>709:l")``. The left side can be left out:
  ``"=>rgb:l"`` takes the matrix and range from the frame properties. Rules, examples and errors:
  :ref:`two-part matrix form <matrix_two_part_form>`.
  A string with ``=>`` is an error where there is no matrix conversion (RGB to RGB); it was ignored there.
- YUV to YUV matrix conversion with the two-part ``matrix`` string: ``ConvertToYUV444(matrix="601:l=>709:l")``, in one step,
  without RGB clipping, as the old ColorMatrix plugin did. Only the matrix changes, not the primaries: acceptable for
  601 <-> 709, not recommended for 2020. See :ref:`YUV to YUV <matrix_yuv_to_yuv>`.
- 16 bit float (half) formats (interface 15): format names ``YUV420PH`` ... ``RGBPH``, ``RGBAPH``, ``YH``,
  ``YAH`` and ``F16`` aliases (``YUV420PF16``, ``YF16``...); :doc:`BuildPixelType <corefilters/buildpixeltype>`
  ``bits=16.0``; :doc:`BlankClip <corefilters/blankclip>` makes them; ``IsFloat16`` and ``IsFloatSample``
  (:doc:`clip properties <syntax/syntax_clip_properties>`). :doc:`ConvertBits <corefilters/convertbits>` and
  :doc:`ConvertToXXX <corefilters/convert>`: ``bits=16.0`` and 16 bit float sources;
  :doc:`ColorBars <corefilters/colorbars>` and :doc:`Version <corefilters/version>`: 16 bit float ``pixel_type``.
  Every built-in filter takes 16 bit float clips: the result is the filter's 32 bit float result, rounded once to
  16 bit float (x86 F16C/AVX-512 and ARM64 NEON code, bit-identical to C); filters that only move samples keep
  them. :doc:`Expr <corefilters/expr>` reads and writes 16 bit float (``format="YUV420PH"`` too),
  :doc:`Overlay <corefilters/overlay>` ``output="YUV420PH"``; :doc:`ShowRed, ShowY etc. <corefilters/showalpha>`,
  :doc:`MergeRGB <corefilters/mergergb>` give 16 bit float formats from 16 bit float sources. The runtime functions
  (AverageLuma, the *Difference* functions, YPlaneMax..., PlaneMinMaxStats) give the values of the 32 bit float
  copy. Plugins get 16 bit float clips as they are.
- RGBAdjust, 32 bit float: channels with gamma 1 (the default) skip ``pow``; same output, 4-11x quicker.
- ConvertBits: 32 bit float range change (``fulls`` != ``fulld``) with AVX2 and AVX-512 code (FMA, up to 1 ULP
  different from the C/SSE2 code). Whole frames are memory bound (same speed); it is used by the 16 bit float paths.
  16 bit float range changes (half to half, half to and from 32 bit float) are one fused pass on AVX2/AVX-512 CPUs.
- Expr, x64, AVX-512 CPUs: AVX-512 (zmm) JIT code, 16 pixels per register and 32 vector registers. Same output as the
  AVX2 code; 1.6-2.3x faster at 1920x1080 (8 bit always, 32 bit float when not memory bound). ``SetMaxCPU("avx2")``
  gives the AVX2 code.
- Expr, aarch64 (Linux, Windows on ARM64, macOS): NEON JIT code instead of the C interpreter, for everything the x86 JIT
  handles (``asin``, ``acos``, ``atan`` stay in C). Same output as the C code; the math functions (``exp``, ``log``,
  ``pow``, ``sin``, ``cos``, ``tan``, ``atan2``, ``%``) give exactly the x86 AVX2 results. Raspberry Pi 5, 1920x1080:
  4-9x faster for simple expressions, 12-35x for relative pixel kernels. ``opt=1`` or ``SetMaxCPU("none")``
  gives the C code.
- Expr: new int parameter ``opt``, the highest code path for tests and speed comparisons, as in MaskTools2:
  0 auto (default), 1 C, 2 SSE2, 3 SSE4.1, 4 AVX (as 3), 5 AVX2, 6 AVX-512; aarch64: 1 C, any other value NEON. It
  replaces the debug parameters ``optAvx2`` and ``optSSE2``, which are removed (naming them is an error now):
  ``optSSE2=false`` -> ``opt=1``, ``optAvx2=false`` -> ``opt=3``. ``optSingleMode`` and ``optVectorC`` stay.
- Arrays: indexed assignment ``a[12] = 3`` (same as ``a = ArraySet(a, 3, 12)``), ``a[1, 2] = v`` and ``a[1][2] = v``,
  ``d["key"] = v`` (replace or append ``[key, v]``), mixed keys and indexes ``s["ch", "FR", 1] = v``, ``a[] = v`` and
  ``a[1][] = v`` (append), ``global a[i] = v``. ``ArrayGet`` accepts mixed integer indexes and string keys, one per
  level, so ``s["ch", "FR"]`` reads the same as ``s["ch"]["FR"]``.
  Reading ``a[i]`` from a variable copies only the element (before: the whole array, then the element), and
  ``a = ArraySet(a, ...)``, ``ArrayAdd``, ``ArrayIns``, ``ArrayDel`` with the same variable on both sides change the
  stored array in place (before: about four whole-array copies). The results are the same as before; when a plugin
  or script function replaces one of these functions, or the variable comes from another scope, the original call
  runs. Per operation, before -> now (i7-11700):

  ======================  ==============  ==============  ===============  ==================
  operation               10 elements     100 elements    1000 elements    10000 elements
  ======================  ==============  ==============  ===============  ==================
  read ``a[i]``           5.4 -> 0.18 µs  14 -> 0.18 µs   95 -> 0.18 µs    940 -> 0.5 µs
  set ``a[i] = v``        6.1 -> 0.2 µs   20 -> 0.2 µs    157 -> 0.2 µs    1600 -> below 2 µs
  append ``a[] = v``      5.3 -> 0.23 µs  13 -> 0.6 µs    80 -> 3.5 µs     880 -> 30 µs
  dictionary, n keys      18 -> 1.5 µs    134 -> 5.6 µs   1280 -> 51 µs
  ``ArraySize(a)``        4.2 -> 0.16 µs  15 -> 0.2 µs    65 -> <1 µs      720 -> <1 µs
  ``a = ArraySort(a)``    5.0 -> 0.4 µs   20 -> 4.4 µs    175 -> 63 µs     2400 -> 1350 µs
  ======================  ==============  ==============  ===============  ==================

  Append: the average while the array grows from 0 to n. 3 levels deep (100x10x10): 2.7 ms -> 0.4 µs.
  ``ArraySize(a)`` and ``ArraySort(a)`` of a variable read the stored array (passing an array to a function copied
  it 9 times), and ``a = ArraySort(a)`` sorts it in place; ArraySort: shuffled integers, the rest is the sort.
  Function calls: an array argument is copied once, when the variable is read (built-in and plugin functions: twice,
  the filter keeps its arguments); before 13 times to a script function, 24 when it returned the parameter, 9 to a
  built-in function; ``b = a`` once instead of 5 times. Values are moved now where a temporary was copied (a
  core-only move of ``AVSValue``, no interface change: plugins receive the same arguments). Per call at
  10 / 100 / 1000 elements: ``f(a)`` 5.9 / 18 / 119 µs -> 4.9 / 4.9 / 15 µs, ``IsArray(a)`` 4.5 / 14 / 76 µs ->
  3.5 / 4.9 / 21 µs, ``b = a`` 0.5 / 3.5 / 32 µs -> 0.2 / 0.9 / 9 µs.
  Arrays of more than 32767 elements: an array level can have up to 2147483646 elements (memory permitting), the
  "array size limit (32767)" errors are gone. Up to 32767 elements nothing changes for plugins; a larger array has
  the internal type ``'A'`` (the size field is 16 bit) and is an array for the interface: C++ ``IsArray``,
  ``ArraySize``, ``GetType``, ``operator[]`` (C++ plugins need no rebuild), C ``avs_val_is_array``,
  ``avs_get_array_size``, ``avs_get_array_elt``, ``avs_val_get_type``. Reading the ``AVS_Value`` fields directly
  (inline ``avs_is_array``, ``avs_array_size``) shows no array. AviSynth 2.5 and pre-V11 C plugins get an error
  when such an array is passed to them. See :ref:`avs_get_array_size <c_avs_get_array_size>`.
  See :doc:`Arrays <script_ref/script_ref_arrays>`.
- UTF-8 scripts with BOM: a script file or text that starts with a UTF-8 BOM is a UTF-8 script. ``Import`` (before:
  refused on Windows) and ``Eval`` (before: syntax error, also ``Import`` on Linux/macOS) skip the BOM. In such a script
  an optional ``bool utf8`` parameter that the script did not pass gets ``true`` (``Import``, ``Exist``,
  ``LoadPlugin``, ``AviSource``, ``WAVSource``, ``Subtitle``, ``Text``, ``MessageClip``..., plugins that declare one,
  script functions), and ``ScriptName``/``ScriptFile``/``ScriptDir`` return the UTF-8 form. Texts evaluated from it
  (``Eval``, ``ScriptClip``, ``ConditionalFilter``, ``WriteFile``...) are UTF-8 too; each imported file is decided by
  its own BOM. A plugin function called from it that calls another function (e.g. GRunT's ``WriteFile``, which
  replaces the core one) passes the ``utf8=true`` on. Scripts without BOM: unchanged. UTF-16/32 files are refused
  with a clear message on every OS. See :ref:`script encoding <syntax-script-encoding>`.
- New ``utf8`` parameter for every core function and bundled plugin that takes a file or folder name and had none:
  :doc:`WriteFile, WriteFileIf, WriteFileStart, WriteFileEnd <corefilters/write>`,
  :doc:`ConditionalReader <corefilters/conditionalreader>`, :doc:`Compare <corefilters/compare>` (``logfile``),
  :doc:`SetLogParams <syntax/syntax_internal_functions_debug>`, ``SetWorkingDir``,
  :doc:`ImageWriter <corefilters/imagewriter>`, :doc:`ImageReader, ImageSource, ImageSourceAnim <corefilters/imagesource>`,
  :doc:`SuperEQ <corefilters/supereq>` (preset file), ``LoadVirtualdubPlugin``. The name is UTF-8 (Windows); ``true``
  by default in a UTF-8 script with BOM, so e.g. ``WriteFile(ScriptDir() + "log.txt", ...)`` works there.
  :doc:`DirectShowSource <corefilters/directshowsource>` applies its ``utf8`` to the ``logfile`` too. ImageSeq: DevIL
  takes ANSI names only, a name outside the code page is read and written by ImageSeq and given to DevIL in memory.
  ConditionalReader skips a UTF-8 BOM at the start of its file. File names in the error messages of these functions
  (and of DirectShowSource) are UTF-8 now, also when the name was given in ANSI, as in ``Import`` and ``AviSource``.
- Overlay, Layer, Subtitle, Text: chroma of subsampled formats: low-pass filter kernels instead of point samples.
  ``top_left`` on 4:2:0 (3x3), 4:2:2 and 4:4:0: ``[1 2 1]``. 4:1:1 and 4:1:0: ``[1 2 3 4 3 2 1]/16`` (co-sited) and
  ``[1 3 5 7 7 5 3 1]/32`` (centred) per axis, also instead of the centred box; 4:1:0 ``left``, ``bottom_left``,
  ``DV`` get a new 7x8 kernel, ``top`` is centred. Mask edges are clamped. Output changes for these
  placements; see :doc:`Overlay <corefilters/overlay>` ``placement``.
- Text and Subtitle: all chroma samples reached by the kernel are drawn, also those
  beside the chroma blocks of the text.
- Frame properties: ``_Range`` is added, the number follows ITU-T H.273, as in VapourSynth: 1 is full, 0 is limited.
  ``_ColorRange`` stays reserved and it is its older name with 0 and 1 swapped: the two are one property, the frame holds it
  as ``_Range``. Plugins and scripts of any version reach it by both names. Key lists give ``_Range`` only, ``propGetAll``
  and ``propShow`` both. See :doc:`frame properties <syntax/syntax_internal_functions_frame_properties>`.
- New ``ListAutoloadedFunctions(utf8)``: the names of the functions of the autoloaded plugins, one per line, exactly
  as registered. Needed because ``$PluginFunctions$`` is one space separated string: the canonical name
  ``<plugin file name>_<function>`` of a plugin whose DLL/.so file name has a space could not be held in it, the space
  split it in two. There such spaces are now written as ``_`` (one entry per name, but not the exact name, it cannot be
  called in that form). Use ``$Plugin!<name>!Param$`` for the parameters of each name.
  See :doc:`plugins <syntax/syntax_plugins>`.
- New ``$Plugin!<name>!Params$`` variable for hosts (calltips): the parameter strings of every overload of a
  built-in or plugin function, one per line. ``$Plugin!<name>!Param$`` holds only the last registered overload
  (e.g. ``propSet`` with a clip value, of its six) and stays as it was. The main form of AssumeFPS, ChangeFPS,
  ConvertFPS, AlignedSplice, UnalignedSplice, MergeChroma, MergeLuma, Assert, ArraySet, ArrayDel and SetFilterProp
  is now registered last, so ``!Param$`` gives it; scripts pick the same overloads as before.
  See :doc:`plugins <syntax/syntax_plugins>`.
- New :doc:`AudioStats <corefilters/audiostats>`: audio levels (peak, RMS, clipped samples, loose peak), also per
  channel, as an array of named values at script load time.
- SSRC: keeps the last 4 seconds of its output and runs one ``GetAudio`` at a time (own lock, ``MT_NICE_FILTER``:
  the video before it is not serialized). A reader that is behind (the host reading
  the audio while a filter requests it in ``GetFrame``, e.g. an audio visualizer under Prefetch) gets the same
  samples without a restart: bit-identical to a sequential read, and about 25% faster in that case.
- SuperEQ: the same 4 second output history and ``GetAudio`` lock; in the same test 80.5 s -> 12.7 s, and the
  host audio is bit-identical to a sequential read.
- TimeStretch: the same 4 second output history and ``GetAudio`` lock; in the same test the host audio is
  bit-identical to a sequential read (it differed in 94% of the bytes).
- Frame cache sizing: a cache grows when an evicted frame is requested again, but at most 32 slots in a row
  unless frames come back steadily (evicted at least twice, and the cache is catching up with them: bookmarks, loops,
  random access in a range; not a range replayed from the start each time further), or the added slots are hit.
  A cycle longer than 64 frames must fit, together with the long cycles of the other caches, in half of SetMemoryMax.
  A cache gives slots back when only its front is used (down to 0 when it is never hit, never below the deepest
  slot that was ever hit).
  AvsPmod bookmarks (30 bookmarks on QTGMC: 138 ms per jump in 3.7.6, cached from the 3rd cycle on) and stepping
  back after playing (#379: 2.4 GB and still growing, now 410 MB) are both cached; encoding is unchanged or faster.
  When a cache grows to keep a frame, the caches below it do not grow for it; ``SetCacheMode(CACHE_OPTIMAL_SIZE)``
  makes them not store it either. See :ref:`SetCacheMode <setcachemode>`.
  (`issue #270 <https://github.com/AviSynth/AviSynthPlus/issues/270>`_,
  `issue #379 <https://github.com/AviSynth/AviSynthPlus/issues/379>`_)
- Prefetch: while no steady step is found (random jumps, bookmarks, seeking), no frames are prefetched, except
  right after a jump of at most max(4, frames) frames from one of the last 4 requests (several filters reading
  one Prefetch at different positions keep their read-ahead). Random seeking on QTGMC 40% quicker, AvsPmod bookmark
  cycling about 6x quicker; playing, encoding and out-of-order forward reading are unchanged.

Build environment, Interface
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
- Fix: build failed with a current macOS SDK (libc++ of MacOSX 27.2): ``cache.cpp`` used ``free``/``realloc``
  without including ``<cstdlib>``. Found with a Windows-hosted cross build for macOS arm64.
- Fix: macOS x86_64 build on an Apple silicon Mac failed (NEON was switched on from the host CPU):
  ``CMAKE_OSX_ARCHITECTURES`` picks the SIMD code now. A universal binary is two builds joined with
  ``lipo -create``; a one-pass ``arm64;x86_64`` build stops with a message saying so.
- Fix: GCC build with LTO (link-time optimization) failed with "inlining failed in call to 'always_inline'
  ... target specific option mismatch" in the SSE4.1 Overlay/Layer mask row preparation (x86/x64).
  (`issue #531 <https://github.com/AviSynth/AviSynthPlus/issues/531>`_)
- Fix: CMake with Ninja (or NMake) and MSVC, clang-cl or icx-cl, without ``-DCMAKE_BUILD_TYPE``, gave an unoptimized
  Debug build (``/Od /RTC1``) instead of Release; and every file warned D9025 "overriding '/EHs' with '/EHa'".
  The Release default is set before ``project()`` now, and CMake's default ``/EHsc`` is removed (the targets use
  ``/EHa``). The Visual Studio generator and GCC/Clang were not affected. The Release default of 3.7.5 never worked
  for MSVC; both existed since the CMake build has /EHa.
- Fix: Clang on Linux: the build linked LLVM's libc++, though it was compiled with GCC's libstdc++; without the
  ``libc++-dev`` package it failed with "cannot find -lc++". Now the library that Clang really uses is linked, also in
  ``avisynth.pc``. macOS and llvm-mingw builds do not change. Existed since 3.7.3.
- Interface version 15: 16 bit float (half precision) samples, the first step of Float16 support. Sample bits code 3
  (``CS_Sample_Bits_F16``), the formats ``CS_YUV444PH``, ``CS_YUV422PH``, ``CS_YUV420PH``, ``CS_YUV440PH``,
  ``CS_YUV411PH``, ``CS_YUV410PH``, ``CS_YH``, ``CS_RGBPH``, ``CS_RGBAPH``, ``CS_YUVA444PH`` ... ``CS_YUVA410PH``,
  ``CS_YAH`` (C: ``AVS_CS_xxx``). ``BitsPerComponent()`` is 16 and ``ComponentSize()`` 2 for them, as for 16 bit
  integer: new ``VideoInfo::IsFloat16`` and ``IsFloatSample`` (C: ``avs_is_float16``, ``avs_is_float_sample``)
  tell the sample type. Frames of these formats can be created. ``avisynth_c.h``: ``AVSC_HEADER_INTERFACE_VERSION``
  macro; C API loader: ``has_at_least_v15``. Script names ``YUV420PH`` ... ``RGBPH``, ``RGBAPH``, ``YH``, ``YAH``, and
  aliases like the F32 ones: ``YUV420PF16`` ... ``RGBPF16``, ``YF16``, ``YAF16``. No conversions or filters yet.
  See :ref:`API V15 <api_v15_whats_new>`.
- Fix: MinGW/llvm-mingw builds (Windows ARM64, GCC x86/x64) had no version resource in ``AviSynth.dll``, so the
  File and Product version showed n/a. The resource is now compiled for MinGW too, as it is for MSVC. Its copyright
  sign is written as ``(C)``, because llvm-rc rejects the cp1252 character. Existed since 3.4.0.
- Linux/macOS: the core exports only the C API (``avs_*``) and ``CreateScriptEnvironment`` / ``CreateScriptEnvironment2``,
  as the Windows DLL does (about 5000 symbols before). Hidden default symbol visibility, and on ELF platforms
  (Linux, BSD) also a linker version script generated from ``avisynth_c.h``. Plugins no longer get the core's ``BitBlt``,
  ``GetBitmapFont``, ``DrawString*``, ``UnQuote``, ``AVS_linkage`` etc. substituted for their own copies when a host
  loads the core with ``RTLD_GLOBAL``. The type_info of ``AvisynthError`` and ``IScriptEnvironment::NotFound`` stays
  exported (new macro ``AVS_EXCEPTION_EXPORT``): with libc++ (macOS, Linux clang) a host's or plugin's ``catch``
  matches them by address.
- New macro ``AVS_PLUGIN_EXPORT`` (``avs/capi.h``) for plugin entry points: ``__declspec(dllexport)`` on Windows,
  default symbol visibility on POSIX, for plugins built with ``-fvisibility=hidden``. ``AVSC_EXPORT`` of C plugins
  does the same. See :ref:`Exporting the plugin entry point <cplusplus_plugin_export>`.
- Interface version 14.1 (``AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION`` 1), no API change: it marks the ``_Range`` /
  ``_ColorRange`` alias. C API loader: new ``has_at_least_v14_1``.
- Interface version 14.2 (``AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION`` 2), no API change: it marks UTF-8 scripts with BOM,
  so a host can check before it passes a BOM text to ``Eval``. C API loader: new ``has_at_least_v14_2``.
  See :doc:`What's new in the API <FilterSDK/FilterSDK>`.
- C API loader moved from the installed headers to the ``FilterSDK/c_loader`` samples (source: ``distrib/``).
  Copy the chosen loader and ``avisynth_c_loader_common.h`` into your project.
  CMake location: ``share/doc/avisynth/examples/c_loader``.
- New C++17 loader ``avisynth_c_loader.hpp`` (``avsc::Library``), with automatic reference cleanup and API helpers.
  The C variant targets C11; both share compatibility handling and released-version capability flags.
  See :ref:`Dynamic loading<c_api_dynamic_loading>`.
- C API loader: improved load-error diagnostics (``avs_load_library_ex`` / ``lib.error()``), UTF-8 on Windows.
  Windows paths no longer use a fixed ``MAX_PATH`` buffer; OS long-path rules still apply.
- C API loader: ``avs_attach_library`` / ``lib.attach()`` acquires a reference to an already-loaded core.
  For plugins, ``avs_bind_plugin_library`` / ``lib.bind_plugin()`` binds without retaining a library reference
  or requiring cleanup at plugin unload. The host must keep the core loaded throughout plugin activity.
- C API loader: new ``has_frame_props`` flag: V9+ and all V8/V9 frame property functions present (false on Win32 3.7.1,
  which is V9 but exports them only with decorated names). Win32 3.7.1 is detected as V9, not V8.
- C API loader: host examples and a plugin example covering both C entry points and 64 bit values.
  Plugin initialization is synchronized with C11/C++ atomics, without TLS or synchronization cleanup.
- C API loader: fallbacks for selected missing APIs on older cores, including V11 value accessors.
  Details and platform restrictions: :ref:`Dynamic loading<c_api_dynamic_loading>`.
- ``avisynth_c.h``: the variadic ``avs_sprintf`` is declared ``__cdecl`` (new ``AVSC_API_VARARGS``, ``AVSC_CC_VARARGS`` in ``avs/capi.h``).
  32 bit clang warned that ``__stdcall`` is ignored on a variadic function. Same ABI and export name as before.
- C API loader: on 3.7.4/3.7.5 (V11, V11.1) functions registered with the same ``user_data`` (e.g. NULL) could get
  mixed up. The loader's ``avs_add_function(_r)`` now registers each one with its own ``user_data`` and passes the
  plugin's own ``user_data`` on to it.
  See :ref:`Dynamic loading<c_api_dynamic_loading>`.
- C API loader: compiles in strict ISO C mode on Linux too (``gcc -std=c11``: ``PATH_MAX`` was missing).
- Windows release: ``make_release.bat`` builds the whole release in one run (all variants, installers, files-only pack,
  PDB files, checksums). The default x86/x64 build is for Windows 10 and later (clang-cl with ``-ClangCL``, MSVC v145 without it;
  MSVC is then the ``_msvc`` download); Windows 7 has its own build and installer (``_win7``, v143 toolset 14.44 and its
  redistributable); XP and ARM64 are separate packages. See :doc:`contributing/release_full_build`.
- Windows installers: ImageSeq has DevIL and its image libraries linked in statically, in every installer
  (ARM64 and XP included): no ``DevIL.dll`` is installed into the system folder any more.
- Installer script: build folders, redistributable names and the minimum Windows version are defines, so one script builds
  the Windows 10+, Windows 7, XP and ARM64 installers.

Bugfixes
~~~~~~~~

Most of these bugs were found by AddressSanitizer (ASan) and UndefinedBehaviorSanitizer (UBSan) builds, or by comparing
the output of the different CPU paths, then analysed and fixed with AI tools. Some were reported by users.

Bugs in normal use
^^^^^^^^^^^^^^^^^^
- Fix (#534): ``VideoFrame::GetPixelType()`` (C: ``avs_video_frame_get_pixel_type``) was wrong for YUV 4:4:4 and 4:4:0
  (YV24 became YV411) after propSet, propDelete, propClearAll, propCopy, Crop, SeparateFields, SeparateRows, SwapUV and
  in plugins that use ``MakePropertyWritable`` or ``SubframePlanar``. The clip's ``VideoInfo`` and the pixels were right.
  Existed since 3.7.3.
- Fix: script parser: a name that starts with a digit gave no error, ``60fps = 24`` set a variable ``fps``. A letter,
  ``_`` or a second decimal point directly after a number is an error now: ``'60fps' is not a valid number, and a name
  cannot start with a digit``. ``60 fps=24`` and ``a=1 b=2`` in one line remain valid. See
  :ref:`Variables <syntax_number_end>`. Existed since classic AviSynth.
- Fix: :doc:`BlackmanResize <corefilters/resize>`: ``keep_center`` and ``placement`` were read from the wrong
  argument slots and had no effect (``keep_center`` was always true, ``placement`` always "auto").
  Existed since 3.7.4.
- Fix: :doc:`SkewRows <corefilters/skewrows>`, above 8 bit: the padding of the last line was byte 128 (10-14 bit:
  out of range, 32 / 16 bit float: black); now mid grey for every format. Existed since 2016 (Y16 / Y32 input).
- Fix: :doc:`BlankClip <corefilters/blankclip>`, :doc:`AddBorders <corefilters/addborders>`,
  :doc:`LetterBox <corefilters/letterbox>`, YUVA 10-16 bit: the alpha of ``color`` was shifted, not full range
  (an opaque $FF gave 65280 at 16 bit); now 255 gives the maximum, as for RGB(A), 32 bit float and ConvertBits.
  Existed since the 10-16 bit formats (2016).
- Fix: VirtualDub filter proxy, 32 bit float input: the error message said "colorspaces are supported".
  Existed since 3.4.0.
- Fix: FlipVertical, FlipHorizontal on Y+Alpha (YA) clips: the alpha plane was not copied, it held garbage.
  Existed since 3.7.6 (new YA formats).
- Fix: ColorKeyMask, 32 bit float: every color darker than the key color was keyed (only the upper side of the
  tolerance was checked). Existed since r2487.
- Fix: MultiOverlay on Y+Alpha (YA) clips stopped with an error ("GetPlaneWidthSubsampling not available").
  Existed since 3.7.4.
- Fix: a clip made on one host thread while another host thread was inside a frame request (AvsPmod editing a
  script while a frame was still being drawn) got no frame caches at all: the frames read by its filter
  constructors were recalculated over and over, the refresh did not return for minutes, and playback stayed slow
  afterwards. Threads not started by AviSynth shared one set of per-thread counters, so the new clip counted as
  made from inside a frame request (like ``ScriptClip``). Existed since 3.6.0.
- Fix: a script opened by ``AviSource`` (``AviSource("x.avs")``) failed with "Not supported frame data transfer"
  under a ``Prefetch`` in the outer script, when the opened script had ``ColorBars``, ``BlankClip``, ``MessageClip``
  or an explicit ``OnCPU``. The CPU devices of the two environments are now taken as the same device.
  Existed since 3.6.0.
- Fix: Prefetch locked only to step +1 from a cold start: SelectEven/SelectEvery after Prefetch, playing backward or
  a GUI stepping by 2 kept prefetching the next frames, which nobody asked for. Any constant step locks now
  (step 2: 30% quicker, step 4 and backward about 45% on QTGMC). Existed since AviSynth+ MT (2014).
- Fix: AvsPmod with many bookmarks (10 or more on QTGMC) recalculated every bookmark on every visit since 3.7.6, the
  frame caches did not grow for them. Regression since 3.7.6, see the frame cache sizing change above.
- Fix: a script switching between two branches that read the same source a few frames apart (``ScriptClip``
  returning ``TDecimate()`` or ``ChangeFPS(24000,1001)`` of one LWLibavVideoSource) played the second branch at a
  crawl, 100% CPU: the source cache did not keep frames read again only once, every request was a backward seek.
  1080p, 2400 frames: 3.7.6 218 s, now 8.9 s (3.7.5: 10.5 s in the same run). Regression since 3.7.6, see the
  frame cache sizing change above.
- Fix: Subtitle, Text and other in-place filters copied the whole frame on every frame behind a filter that requested
  frame 0 once more when the script was loaded (Subtitle/Text read ``_ChromaLocation`` there on 4:2:0/4:2:2/4:1:1/YUY2,
  plugins reading a frame in their constructor did the same): the caches in front grew to 1 slot and never shrank,
  and the slot's frame reference forced the copy. A cache that is never hit shrinks to 0 now. Three Subtitles on
  1080p YV12: 3.7.6 0.79 ms, now 0.44 ms per frame, 0.30 ms with the Subtitle optimization below (3.7.5: 0.27 ms).
  Regression since 3.7.6.
- Fix: near the ``SetMemoryMax`` limit, a growing cache took a slot from the least recently used cache using its own
  size instead of the other cache's size, so the other cache shrank too much or not at all. Existed since AviSynth+
  MT (2014).
- Fix: a GUI play loop longer than the frames fitting under ``SetMemoryMax`` froze (AvsPmod, 800 frames of QTGMC
  resized to 1080p: 0.5-0.9 s per frame from the 3rd round, 6.4 GB at the 4 GB default limit). The last created
  cache (the GUI's display output) was never shrunk, caches grew for loops they could never hold, and every
  allocation over the limit took a slot from every cache. Now the loop is cached where it fits (2.9 ms per frame,
  2.5 GB; ``SetMemoryMax(1024)``: 3.3 ms, 680 MB); the limit stays soft for temporal windows. Existed since 3.4.0.
- Fix: Windows builds made with MinGW GCC or llvm-mingw (the ARM64 release among them) reported 4 physical CPU cores
  on any machine, so ``Prefetch()`` without a thread count used 5 threads. MSVC builds counted the cores of one
  processor group only (at most 64 logical CPUs). Now every Windows build counts the cores of all groups. Existed
  since 2016 (GCC builds of the core).
- Fix: on Linux the physical CPU core count was too low on multi-socket machines and some ARM big.LITTLE chips
  (cores with the same core number in another socket or cluster were counted once). Now the cores are counted from
  the kernel's per-core CPU lists. Existed since 3.6.0.
- Fix: the ``$PluginFunctions$`` list, read by tools such as AVSMeter, split the function names of a plugin whose DLL
  file name contains spaces (e.g. ``TimeStretch 泳装 ű.dll`` gave the entries ``泳装`` and ``ű_TimeStretch``). The
  space is written as ``_`` in the listed name now, so every entry stays one token and the pairs stay aligned.
  The name cannot be called from a script anyway. Existed since 3.7.6.
- Fix: SSRC leaked memory on every seek (backward, or more than 10 seconds forward), never freed until exit:
  e.g. an audio visualizer plugin reading SSRC audio while the host reads it too grew by about 1.3 MB per frame.
  Existed since the SSRC rewrite in classic AviSynth 2.5 (2003).
- Fix: SSRC: after a seek the audio was shifted by up to one input sample against a sequential read (-17..-21 dB
  difference). A restart now begins where the input and output sample grids meet: only float rounding differs.
  Existed since 2003.
- Fix: SSRC: the resampler read uninitialized memory (filter history and a coefficient row); with ``fast=false``
  the output after a seek could differ from run to run, even with huge values. Existed since 2003.
- Fix: SuperEQ: after the first seek it restarted on every following request (filter tables rebuilt, empty
  filter history), and a restart had no preroll: the audio after a seek differed from a sequential read
  (-28..-38 dB). Now it restarts on the block grid of a sequential read with two blocks of preroll:
  bit-identical. Existed since 2003.
- Fix: SuperEQ: bands missing from a settings file had uninitialized gains, they are 0 dB now. Existed since 2003.
- Fix #462 (part 2): autoload of ``.avsi`` files with non-ASCII names (e.g. Hungarian or Japanese characters) failed
  with "Import: couldn't open" on a non-UTF-8 ANSI code page. Regression since 3.7.6; 3.7.5 crashed on names
  outside the ANSI code page. (`issue #462 <https://github.com/AviSynth/AviSynthPlus/issues/462>`_)
- Fix: ``ScriptDir``, ``ScriptName``, ``ScriptFile`` (and ``$ScriptDir$`` etc.) and ``StrFromUtf8`` were cut short, or
  had garbage at the end, when the text had non-ASCII characters and the ANSI code page is multibyte: Chinese, Japanese,
  Korean Windows (code pages 936, 950, 932, 949), or the Windows "Beta: Use Unicode UTF-8" setting or a host with UTF-8
  manifest (65001, then accented letters are enough: for ``C:\Videók\próba.avs`` ``ScriptDir`` gave ``C:\Videók``
  without the closing backslash, ``ScriptName`` ``C:\Videók\próba.avx``). An ANSI character can take 2 bytes (DBCS) or
  up to 3 bytes (UTF-8) for one UTF-16 character, the buffer was sized for one byte each. The ``*Utf8`` variants were
  correct.
  Existed since AviSynth+ r2487 (2017).
- Fix: ``LoadPlugin`` and plugin autoload: a plugin DLL in a folder with non-ASCII characters (e.g. ``C:\Videók\`` or
  ``C:\Users\Pintér\``) failed with "Cannot load file ... code 126" on a non-UTF-8 ANSI code page, also with
  ``utf8=true``. The UTF-8 path was passed to the ANSI Windows API. After loading, the DLL search directory is set
  back, the plugin's folder no longer stays in the host's search path. Regression since 3.7.6.
- Fix: WriteFile, WriteFileIf, WriteFileStart, WriteFileEnd on Linux/macOS: a relative name of a file which did not
  exist yet stayed relative; with ``flush=true`` (the default) the file is reopened at each frame, when the current
  directory is the host's again, so the lines went to another folder. Now the name is made absolute as on Windows,
  ``.`` and ``..`` folded in the text. An empty, invalid or (Windows) too long name gives an error. Existed since 3.5.0 (Linux support).
- Fix: Import of a script whose full path is exactly 260 characters long, or a UNC path (``\\server\share\...``)
  of 260 or more, failed with "couldn't open": the long path prefix was not added, or was wrong for UNC.
  Existed since 3.7.0 (long path support).
- Fix: Windows ARM64 (and MinGW/GCC x86/x64) builds: the ``USER_CLASSIC_PLUGINS`` and ``MACHINE_CLASSIC_PLUGINS``
  autoload folders were not expanded, ``ListAutoloadDirs`` showed ``<current folder>\USER_CLASSIC_PLUGINS\`` instead of
  e.g. the ``plugins64`` folder. ARM64 now reads them from ``PluginDir2_5`` as x86/x64 MSVC builds do (the ARM64
  installer sets it); GCC builds have no classic plugin folder, the macros are removed. Existed since 3.7.4.
- Fix: Linux/macOS/BSD: ``ListAutoloadDirs`` listed the system plugin folder twice (and autoload scanned it twice)
  when an ``LD_LIBRARY_PATH`` entry was the core's install folder. ``AddAutoloadDir`` now keeps a folder only once:
  added again at the end it is ignored, with ``toFront=true`` it is moved to the front. Existed since 3.7.4.
- Fix: Layer (Add, Subtract, Mul, Fast) on subsampled YUV with an odd ``x`` or ``y`` inside the base: the last
  partial chroma column/row read past the overlay's chroma and alpha planes (crash). Those reads now get the
  overlay's edge samples, as Overlay clamps its mask. Existed since 3.7.6.
- Fix: non-Intel builds (aarch64): crash in YUV with alpha to RGB when the bit depth changes, e.g. ``ConvertToRGB32`` from
  10-16 bit or 32 bit float YUVA, or ``ConvertToPlanarRGBA(bits=8)``. Existed since 3.7.6.
- Fix: YUV to planar RGB (and RGB to YUV/Y) conversion from 8-16 bit to 32 bit float, AVX2: memory
  overwrite past the end of the rows (and the last row past the plane) on narrow clips, corrupting the
  first row of the next plane. Existed since 3.7.6.
- Fix: Histogram ``color2``, 10-16 bit limited range, ``bits`` below the clip bit depth: U or V at the top of the range
  (e.g. 1022 and 1023 at 10 bit, ``bits=8``) was plotted outside the panel, overwriting another plane or memory past
  the frame. Existed since 3.7.6.
- Fix: Subtitle (``gdi=true``), 10-16 bit, RGB as well: overflow on a bright background. At 16 bit the edge of white
  text on white wrapped around to dark pixels. Existed since the 10-16 bit support of text overlay (2016).
- Fix: 32 bit float horizontal resize (all resizers), AVX2 and AVX-512: near the right edge of each row the
  source was read past the row end; multiplied by zero padding coefficients, a NaN found there gave NaN
  output pixels, at random (depending on memory content). Existed since 3.7.6.
- Fix: YUV to planar RGB (and RGB to YUV/Y) conversion to 10-14 bit, AVX2: values above 32767 before the
  final clamp were not clamped (e.g. 14 bit target, B channel at high Y and near-maximum U gave ~32800
  instead of 16383). Existed since 3.7.6.
- Fix: ConvertToYUV444/ConvertToY (and the other planar RGB to YUV/Y conversions) from 32 bit float RGB
  to 8-16 bit: the output range scaling depended on uninitialized memory, giving full or limited range
  scaling at random (e.g. 10 bit full range 910 instead of 913), different from run to run.
  Existed since 3.7.6.
- Fix: ConvertToY with ``bits``, and ConvertToY8: the bit depth of a Y or YUY2 source was not changed, e.g.
  ``ConvertToY(bits=16)`` on a Y10 clip gave Y10. Existed since 3.7.6.
- Fix: ConvertToXXXX with ``interlaced=true``, 4:2:0 or 4:1:0 involved: heights which do not give an integral number
  of chroma rows per field (e.g. 720x486 to 4:2:0) were accepted, and the last chroma row was read from outside the
  source frame. Now an error: height must be mod4, or mod8 if 4:1:0 is involved; see
  :doc:`Convert <corefilters/convert>`. Existed since AviSynth 2.6.
  (`AviSynthPlus-UT issue #5 <https://github.com/HomeOfAviSynthPlusEvolution/AviSynthPlus-UT/issues/5>`_)
- Fix: Overlay and Layer, 32 bit float, AVX2, ``left``-sited mask: 4:2:2 read wrong mask samples in the vector loop,
  4:2:0 read mask samples 4 positions off in the scalar tail. Existed since 3.7.6.
- Fix: Text and Subtitle(gdi=false) on 4:1:0: chroma was misplaced if ``y`` was not divisible by 4. Existed since 3.7.6.
- Fix: Histogram ``levels``, 32 bit float, limited range: luma bars were 16 levels too high, levels above 239 piled up
  in the last bar, which shrank the others to 2 pixels. Existed since 3.7.1.
- Fix: Histogram ``levels`` on Y+Alpha clips gave an error, now works as on greyscale. ``color`` and ``color2`` give the
  greyscale error message.
- Fix: Expr, YA clips: a single expression string was applied on the alpha plane too. Now alpha is copied, as on YUVA and
  planar RGBA.
- Fix: Expr: ``x._ColorRange`` on a clip without this frame property read as 0, which means full range, also on YUV.
  Now it is the default of the clip's format: 0 for RGB, 1 (limited) for the others, as in ``ConvertBits``.
  The same for the new name ``x._Range``, with its own numbers: 1 (full) for RGB, 0 (limited) for the others.
- Fix: Layer(op="Subtract") with YUVA clips: the blend weight is the original overlay alpha, not the inverted
  one. Regression since 3.7.6 (test build r4589)
- Fix: ConvertToYUY2 from sources with alpha (planar RGBA, YUVA, YA) gave
  "ConvertYV16ToYUY2: Only YV16 is allowed as input". Alpha is now dropped, as with RGB32/RGB64.
  (`issue #529 <https://github.com/AviSynth/AviSynthPlus/issues/529>`_)
- Fix: AddAlphaPlane refused greyscale (Y) clips; it now gives a YA clip. RemoveAlphaPlane turns
  YA back into Y. Existed since 3.7.6 (new YA formats).
  (`issue #530 <https://github.com/AviSynth/AviSynthPlus/issues/530>`_)
- Fix: crash at closing a script that uses ``Prefetch`` when its clip is also held in a script variable
  (e.g. ``x = last``). Prefetch worker threads could still be running while the environment
  deleted the script functions (a ScriptClip calling a user function, also from ``.avsi`` files) and the
  filter buffers freed at exit (e.g. Levels lookup tables). These are now released after the worker threads end.
- Fix: Loop with audio, when a frame is not a whole number of samples (29.97 fps at 48000 Hz): each pass took the
  rounded-down audio length, the audio drifted against the video (``Loop(1000,2,2)``: 12.5 ms at the loop end), the
  clip was short, and the samples after the loop depended on the request size. Each pass now starts at the sample of
  its first frame. ``Loop()``: the audio is no longer one frame longer than the video. Existed since classic AviSynth.
- Fix: SelectRangeEvery audio: a request starting inside a frame (encoders read in blocks) played up to a frame of
  the skipped audio at the next range and shifted the rest of that request; with ranges that are not a whole number
  of samples (29.97 fps, 48000 Hz) the audio drifted against the video. Each range now starts at the sample of its
  first frame, for any request size. Existed since AviSynth 2.5.5.
- Fix: ConditionalFilter with a source1 shorter than source2: a "false" frame past the end of source1 was source2's
  frame at source1's last frame number (source2 froze), now source2's own frame, as with ``show=true``.
  Existed since classic AviSynth.
- Fix: DeleteFrame with a repeated frame number followed by a smaller one kept a frame: ``DeleteFrame(5, 5, 5, 1)``
  deleted only frame 1. Existed since 2.5.8.
- Fix: DeleteFrame, DuplicateFrame: a frame number outside the clip is ignored; it deleted (duplicated) the last
  frame, or frame 0 for a negative number. Existed since classic AviSynth.
- Fix: ChangeFPS made Prefetch single threaded: it was ``MT_SERIALIZED`` and held the lock while the filters before
  it made the frame. Now ``MT_NICE_FILTER``; ``linear=true`` reads ahead only the dropped frames. A 1280x720
  ``Prefetch(8)`` chain with ``ChangeFPS`` at the same rate: 10.0 -> 1.7 ms per frame. Existed since AviSynth+ MT (2014).
  Srestore (and other scripts keeping state in globals) need their frames in order: use
  ``QTGMC().Prefetch(8).Srestore()``; ``QTGMC().Srestore().Prefetch(8)`` gave wrong frames before this change too.
- Fix: ResampleAudio, Normalize, GetChannel, ConvertToMono, MergeChannels, MixAudio, EnsureVBRMP3Sync made Prefetch
  single threaded for the video before them (``MT_SERIALIZED`` locks ``GetFrame`` too). Now ``MT_NICE_FILTER``
  with a lock around ``GetAudio`` only; output unchanged. ``QTGMC().ResampleAudio(48000).Prefetch(8)`` style scripts:
  about 5.5x quicker (1280x720 Expr chain: 8.8-14.1 -> 1.7-2.4 ms per frame). Regression since 3.7.3.
- Fix: WriteFile (WriteFileIf, WriteFileStart, WriteFileEnd) and Compare made Prefetch single threaded for the video
  before them. Now ``MT_NICE_FILTER``, locking only the expressions, log file and running totals. Frames come out
  in order under Prefetch, before and now; the log lines are the same, their order under Prefetch varies as before.
  1280x720 Expr chain, ``Prefetch(8)``: 7 -> 1.8 ms per frame. Existed since 3.6.0 (WriteFile), 3.4.0 (Compare).
- Fix: WriteFileEnd ignored ``local``: it always used ``local=true``, the given value went to the internal flush
  setting. Existed since 3.6.0.

Accuracy: rounding, limited range levels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Output changes by a rounding step; the values now match ConvertBits and the other paths.

- Fix: Tweak: integer results are rounded on all paths. ``realcalc=true``, chroma at 12-16 bit and chroma from the lookup
  table without ``dither`` truncated: chroma was biased low, ``realcalc=true`` luma could differ from the lookup table.
  Output changes by up to 1 at these paths, see :doc:`Tweak <corefilters/tweak>`.
- Fix: Expr ``cmin``, ``scale_inputs="floatUV"``, 8-16 bit clips: it was half a step too high and rounded up, 17 instead of
  16 at 8 bit, 65 instead of 64 at 10 bit. Existed since 3.5.0 (2020).
- Fix: Histogram ``classic``, 32 bit float, limited range, ``bits`` above 8: bars were not at the same position as at
  integer bit depths.
- AmplifydB: the dB to factor conversion is calculated in double: ``AmplifydB(-peak_db)`` of an
  :doc:`AudioStats <corefilters/audiostats>` value gives the exact factor (was up to one float step off). See
  :doc:`Amplify <corefilters/amplify>`.
- Fix: :doc:`Amplify, AmplifydB <corefilters/amplify>`, :doc:`Normalize <corefilters/normalize>`,
  :doc:`MixAudio <corefilters/mixaudio>`: the factor is kept in double and each sample is multiplied in double,
  rounded once (16/32 bit integer audio was a 17 bit fixed point factor, float audio a float factor). 32 bit audio
  was off by up to several thousand LSB (a gain error, e.g. 0.99999564 instead of 1); a factor of 16384 (+84 dB) or more
  overflowed, below about 1/262144 (-108 dB) the output was silence. 16 bit and float output changes by up to one
  step. New AVX2 and NEON code (Amplify, AmplifydB, Normalize). x86 with AVX2: integer audio 2 to 4.6 times
  faster than before, float up to 2.6 times; without AVX2 up to about 2 times slower. ARM64 (Raspberry Pi 5): 16 bit
  about 1.8 times slower, 32 bit and float the same. Same output on every CPU. Existed since classic AviSynth.
- Fix: Histogram ``"audiolevels"``: the RMS level was calculated from a mean square rounded down to an integer, too
  low near silence (e.g. -96 dB instead of -92.5 dB). dB values use the same formula as ``AmplifydB``; full scale shows
  ``0.00dB`` instead of ``-0.00dB``.
- Fix: Subtitle (``gdi=true``), 10-16 bit YUV: levels were level * 257 instead of a limited range shift: white Y was
  60393 instead of 60160, neutral U 32895 instead of 32768 at 16 bit. 8 bit output is the same as before, see
  :doc:`Subtitle <corefilters/subtitle>`. Existed since the 10-16 bit support of text overlay (2016).
- Fix: Subtitle (``gdi=true``), 32 bit float: chroma was off by half an 8 bit step, neutral chroma was 0.0019 instead
  of 0.0; levels now reach level / 255, white in RGB is 1.0. Existed since the float support of text overlay.
- Fix: Tweak, 32 bit float: ``dither`` was not centred: luma was brighter by about half an 8 bit step, chroma moved
  as well. Existed since AviSynth+ r2290.
  (`AviSynthPlus-UT issue #53 <https://github.com/HomeOfAviSynthPlusEvolution/AviSynthPlus-UT/issues/53>`_)
- Fix: Tweak, 32 bit float: ``coring`` limits and ``bright`` used a 256 scale: white 235 became 234.08, black 16
  became 15.94 by the limit, ``bright=128`` gave half an 8 bit step less. Existed since AviSynth+ r2290.
- Fix: Limiter, Levels, MaskHS, Expr ``ymax``, ``cmin``, ``cmax``, 32 bit float: limits differed from ConvertBits by a
  rounding step. A limit value from ConvertBits was found over the limit: e.g. Limiter(show="chroma") marked U or V of
  16 or 240 as out of range.
- Fix: YToUV without ``clipY``, 32 bit float: the grey Y plane was 126/256, now 126/255, the same as 8 bit limited
  range 126 converted by ConvertBits. Existed since AviSynth+ r2487.
- Planar YUV <-> RGB conversions to 32 bit float (``bits=32``) from 8-16 bit: always calculated in float, the same as
  ``quality=true``. The result is more exact: limited range white gives 1.0 (was up to 1.000039 or 0.999953), and
  ``quality=false`` and ``quality=true`` give the same float output. Not slower.
- Fix: 16 bit planar RGB to YUV or Y with 32 bit float output: limited range RGB (``_Range`` 0) to full range
  output wrapped around above nominal white (65535 gave Y -0.904 instead of 1.096), fixed by the above.

Same output on every CPU, OS and compiler
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The C, the x86 SIMD and the aarch64 NEON paths, or two runs of the same script, gave different output. Found by
comparing them, and by the sanitizer builds (planes left unset kept the content of a reused frame buffer).

- Fix: :doc:`Expr <corefilters/expr>` ``%`` (modulo) in the JIT (x86 and aarch64) was wrong when the quotient
  ``x/d`` was 2^24 or more, even in its sign, and differed from the C path. Now exact everywhere, the same as
  ``fmodf``; an infinite divisor gives ``x`` (was NaN). Existed since r2574.
- Fix: ``Tone()`` (Sine, Square, Triangle, Sawtooth): the samples depended on how the audio was requested. The phase
  was accumulated sample by sample from the start of each request, so one long ``GetAudio`` and smaller requests, or
  a seek, gave different last float bits. The phase is now computed from the absolute sample position,
  strictly as in the formula of :doc:`Tone <corefilters/tone>`. The difference was about 1e-12 at 440 Hz,
  inaudible, but it made the output depend on the read pattern. The output is now deterministic for tests.
  Existed since 2.5.4.
- Fix: Dissolve with overlap 0 (``FadeOut0(0)``..): the last audio sample of the first clip came from the second clip
  (its sample -1) when a request covered the switchover. Existed since classic AviSynth.
- Fix: Expr: ``pow`` with a negative base, x86 JIT: it gave 2.4e38 on any power which was not a constant 2, 3 or 4. Now it follows
  IEEE 754 as the C paths do: an integer power has a real result (``-2 ^ 3`` is -8), a fractional power is NaN. Also
  ``0 ^ 0.25`` was 3.3e-10, now 0. Results of a positive base are not changed.
- Fix: Expr: ``sqrt`` of a negative number gave NaN instead of 0 when the expression did not run in JIT (aarch64, ``acos``,
  ``asin``, ``atan`` in it, ``SetMaxCPU("none")``) or was constant, while x86 JIT gave 0. Now it is 0 on all of them.
- Fix: Limiter with (Degenerated case) min > max (e.g. ``Limiter(200, 100, 180, 50, paramscale=true)``), which is outside the
  documented [min, max] range use: the x86 SIMD paths gave ``max`` for every pixel, the C and the aarch64 NEON
  give ``min`` below ``min`` and ``max`` otherwise. On x86 this case now goes to C as well; min <= max is unchanged.
  Existed since classic AviSynth (8 bit) and since the 10-16 bit Limiter (2016).
- Fix: Expr: a plane with an empty expression (or the alpha plane without an expression) was left unset, its content was
  random, when ``format`` changed the bit depth. Now it is converted to the new bit depth as in ConvertBits: Y, U, V as
  limited range, R, G, B and alpha as full range.
- Fix: ``UToY``, ``VToY``, clips with alpha: the alpha plane of the output was left unset, its content was random.
  Now it is opaque.
- Fix: Histogram ``classic``, ``levels``, ``color``, clips with alpha: the alpha plane of the histogram area was left
  unset, its content was random. Now it is opaque.
- Histogram ``color2``: the alpha plane of the histogram area is opaque, it was 0 in 3.7.6.
- Fix: YToUV with YUVA ``clipU`` and no ``clipY``: the alpha plane of the output was left unset, now it is fully opaque.
  Existed since AviSynth+ r2487.

Crash or hang on unusual parameters or input
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Some were found by AddressSanitizer (ASan) builds: memory access outside the frame or the buffer, division by zero, endless
loop. Most need an unusual parameter or input.

- Fix: :doc:`ConvertFPS <corefilters/fps>` with ``zone``: endless loop when the new frame rate was very low, e.g.
  ``ConvertFPS(0.01, zone=0)``; and with a 0 fps source (``AssumeFPS(0,1)``) a crash, division by zero. Both give an
  error now. Existed since classic AviSynth.
- Fix: ``ArrayAdd``, ``ArrayIns`` and ``ArraySet`` with a new dictionary key past 32767 elements stored a negative
  array size (the size is a 16 bit number): crash at the next use. Now arrays can have more than 32767 elements
  (see Arrays above). Existed since 3.6.0.
- Fix: TimeStretch with 17-32 audio channels crashed the host (any ``tempo``, ``rate`` or ``pitch``, unless
  ``aa=0``): SoundTouch's anti-alias filter wrote past a stack buffer of 16 channels. Fixed upstream in
  SoundTouch 2.4.1, which the release builds use now. More than 32 channels (the SoundTouch limit): a clear
  error at the start. Existed since 3.7.4.
- Fix: SSRC: a request of more than 2^31 samples (all channels) overflowed an ``int`` count; requests are split
  into one-second pieces now. After an error in the source audio SSRC restarts cleanly on the next request.
  Existed since 2003.
- Fix: ``ConvertAudioToFloat`` and the other audio sample type conversions: two audio requests at the same time
  (e.g. two audio visualizers reading the audio in ``GetFrame`` under Prefetch) shared one buffer: wrong
  samples, or a read from freed memory when it grew. Each request has its own buffer now. Existed since
  AviSynth+ MT (2014).
- Fix: the audio cache: two threads reading audio from the same clip (e.g. an audio visualizer in ``GetFrame``
  under Prefetch and the host) crashed or got wrong samples when the cache switched itself on or off: the switch
  freed or reallocated the buffer while the other thread was filling it or copying from it. After an error in the
  source audio the cache could serve unread data. Existed since 3.7.3.
- Fix: ``LoadPlugin("")`` and ``LoadCPlugin("")`` (an empty file name) terminated the whole program (uncaught
  ``std::filesystem`` exception), now the usual "Cannot load file" error. Regression since 3.7.6.
- Fix: SegmentedAVISource, SegmentedDirectShowSource: a file name without extension crashed the host, a name longer
  than 259 characters overflowed a stack buffer. ``clip`` now looks for ``clip.00`` ... ``clip.99``.
  SegmentedAVISource ``utf8=true`` did not find non-ASCII file names. Existed since classic AviSynth.
- Fix: opening a script through Video for Windows (e.g. VirtualDub): a path whose ANSI form is longer than 259
  bytes left a buffer without terminating zero, read past its end. Existed since classic AviSynth.
- Fix: ``PROGRAMDIR`` in ``AddAutoloadDir``: a program path longer than 1039 characters was cut, without terminating
  zero on Windows XP. POSIX: the current folder was set back after ``Import`` only when it was shorter than
  ``FILENAME_MAX`` instead of ``PATH_MAX``; they differ on some systems (e.g. Haiku), not on Linux and macOS.
- Haiku: ``PROGRAMDIR`` in ``AddAutoloadDir`` is the program's folder; it was empty. A program path which cannot be
  read gives an empty ``PROGRAMDIR`` on any system, it threw ``std::out_of_range`` before.
- Fix: AviSynth 2.5 plugins and C plugins before interface version 11: ``GetVar``, ``GetVarDef`` (C: ``avs_get_var``,
  ``avs_get_var_try``) returned a variable holding a 64 bit ``long`` or ``double`` as it is, a type these plugins
  don't know. Now ``int`` and ``float``, as ``Invoke`` results already were; C plugins: array elements as well.
  Existed since 3.7.4.
- Fix: Animate ``user_fn``: a function passed as ``Func(name)`` which cannot be called with ``stage`` crashed the host
  (error message), since 3.7.4; ``OnCPU``, ``OnCUDA`` the same, since 3.6.0. A non-number, NaN or infinity result is an error.
- Animate: the custom function is not called for the start and end frames, these use the given arguments. In between
  its result may over- and undershoot, the values are not clamped to the start..end range (3.7.6 clamped them).
- Fix: Animate, linear integer interpolation is exact, rounded; it could be one off already within 32 bit (since 3.7.4).
  A frame range longer than 2^31 (negative ``start_frame``) overflowed; it works now, though such a range has no
  practical use.
- Fix: ApplyRange, Animate without extra arguments: assertion in debug builds.
- Fix: RGBAdjust, ColorYUV ``analyze=true``: stack buffer overflow in the text of the statistics on very large float pixel
  values or on only NaN pixels.
- Fix: RGBAdjust ``analyze=true``, planar RGB 32 bit float: crash on NaN pixels, which can come from ``Expr`` or from a NaN parameter.
- Fix: ShowFrameNumber, ShowCRC32 ``scroll=true``: division by zero when ``size`` is larger than the clip height, which is also
  the default ``size`` on a clip less than 24 pixels high.
- Fix: ShowFrameNumber, ShowCRC32: ``size`` of 0 or below, NaN or too large never finished. Now an error: it must be between 1
  and 1000000.
- Fix: YToUV accepted clips which do not fit the output frame, and wrote past the plane rows: different bit depth,
  packed or planar RGB for V or Y; RGB24, RGB48, planar RGB without alpha or YUY2 for A. These are errors now.
  RGB32 and RGB64 as ``clipA`` give their alpha plane; see :doc:`Swap filters <corefilters/swap>`.
  Existed since AviSynth+ r2487.
  (`AviSynthPlus-UT issue #8 <https://github.com/HomeOfAviSynthPlusEvolution/AviSynthPlus-UT/issues/8>`_)
- Fix: 8 and 16 bit horizontal resize, AVX-512: some kernels could read up to ~120 bytes past the end of the
  source frame buffer on the last row (possible access violation; the output was not affected).
  Existed since 3.7.6.
- Fix: script parser: stack overflow (script error or the host crashed) on 58 or more function calls nested into each
  other on x64, now more than 600. Classic AviSynth (32 bit) gave a script error above 118.
- Fix: Histogram ``"audiolevels"``: stack overflow (the host crashed) on a low frame rate with a high sample rate
  or many channels, when one frame's audio was above about 1 MB: e.g. 5.1 48 kHz at fps 0.5 (2 s per image), or
  5.1 96 kHz at 1 fps. Existed since classic AviSynth.
- Fix: ``ChangeFPS(0)`` crashed (integer division by zero), now an error. Existed since classic AviSynth.
- Fix: Expr, C code path: ``pow`` with exponent 3 at the deepest point of an expression (e.g. ``"x 3 pow"``)
  wrote past the end of the evaluation stack (crash or memory corruption). The C path runs on non-x86 CPUs,
  with ``opt=1`` (formerly ``optSSE2=false``), and for expressions using ``asin``, ``acos`` or ``atan``. Existed
  since AviSynth+ r2542.

Undefined behaviour, NaN or degenerated parameters, cosmetics
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Undefined behaviour (UB): an operation whose result the C++ standard leaves open, e.g. a NaN converted to an
integer or a shift by 32 bits; the compiler may do anything. Here the result was not used or was the same on the
tested platforms. Some were found by UndefinedBehaviorSanitizer (UBSan) builds.

- Fix: resizers: a target width that does not fit the chroma subsampling gave "destination height must be a
  multiple of"; it says width now. Existed since AviSynth+ r1555 (2013).
- Fix: ResampleAudio: the input kept from the previous request was moved with ``memcpy`` on overlapping memory
  (``memmove`` now). Output unchanged. Existed since 2005.
- Fix: ``AudioSamplesFromFrames`` (used by Trim, AudioDub, BlankClip, AssumeFPS and others): the 64 bit product of
  frames, sample rate and frame rate denominator overflowed on degenerate frame rates. E.g. at 192 kHz with a
  denominator of about 2^30, after about 46 000 frames, the sample positions became garbage or negative. The
  result is now exact, saturated to the 64 bit maximum when it does not fit. Other values are not changed.
  Existed since classic AviSynth.
- Fix: ``FramesFromAudioSamples`` (used by several filters, e.g. Trim and Histogram): ``samples * fps_numerator``
  overflowed 64 bits for a large frame rate numerator and many samples (above about 2^31 samples with a numerator
  near 2^32). The result is now exact, saturated to the int range. Other values are not changed.
  Existed since classic AviSynth.
- Fix: the C API helpers ``avs_audio_samples_from_frames`` and ``avs_frames_from_audio_samples`` in ``avisynth_c.h``
  had the same overflow. They are inline functions, so a plugin gets the fix only when it is rebuilt with the new
  header. Plain C99, no 128 bit integer type. Existed since classic AviSynth.
- Float parameters of the built-in filters which are not a number (NaN) or infinite give an error, when the filter uses them.
- Fix: Normalize on a silent track: the factor was infinite, float output NaN, 16 bit undefined. The track is left
  as it is now.
- Fix: Normalize, 16 bit: the peak search stopped at the first 32767 (or -32767), a later -32768 was not seen: the
  factor could be one step too large, e.g. ``Normalize(0.5)`` of a full scale square wave gave -0.500015.
- Fix: resizers, Bob, and ``param1``, ``param2``, ``param3`` of the ``ConvertTo...`` filters, AddBorders and LetterBox: NaN
  and Inf were accepted, the result was undefined and differed by platform. Now an error, as are ``src_left``, ``src_top``,
  ``src_width``, ``src_height`` too large for the resizer.
- Fix: NaN passed the range check of Tweak (``startHue``, ``endHue``, ``minSat``, ``maxSat``, ``interp``), MaskHS (same
  without ``interp``), Histogram ``factor``, AddAlphaPlane (``opacity``, ``mask``), ShowSMPTE ``fps``. Now an error.
- Fix: ``Format``, ``propShow`` and the other users of the shortest exact number form gave one digit
  more than needed for a few powers of two: 37 of the 2098 double and 3 of the 277 float powers of two,
  e.g. 2^-24 gave ``5.9604644775390625e-08`` (17 digits) instead of ``5.960464477539063e-08``. The value
  read back exactly; only the last digit was superfluous. Existed since 3.7.6.
- Planar YUV <-> RGB conversions, float inside calculation (``quality=true``, full range, 16 bit RGB to YUV, float
  sources): the C path computes in the same order as SSE2 (pre-scaled coefficients), so C vs SIMD tests compare clean.
- Fix: the XP installer never installed its Visual C++ redistributable (14.27): the file was copied under its versioned name
  while the installer started ``VC_redist.x86.exe``/``VC_redist.x64.exe``, and the redistributable was included only in builds
  defined with the modern one. On a clean XP, AviSynth+ then did not start (``MSVCP140.dll`` not found). Existed in the 3.7.6 XP installer.

Optimizations
~~~~~~~~~~~~~
- Optimization: ConvertToRGB32, ConvertToRGB24 (and ConvertToRGB giving these) from 8-16 bit planar YUV(A): chroma
  upsampling, matrix and packing in one filter, row by row, instead of a 4:4:4 and a planar RGB frame in between.
  Same output for every matrix, ``ChromaInPlacement`` and ``chromaresample``, also with ``interlaced=true``. AVX2, AVX-512
  and NEON code. 2160p to RGB32, one thread, AVX-512 / AVX2, ms per frame: YV12 bicubic (default) 10.5 / 16.3 -> 3.9 / 4.9,
  YV12 point 10.5 / 14.4 -> 2.1 / 2.4, 10 bit 4:2:0 bicubic 18.6 / 22.4 -> 5.0 / 6.8, YV24 4.8 / 4.5 -> 2.4 / 2.6.
  RGB24, and limited range RGB from more than 8 bits, gain less. Float sources, 4:4:0, ``quality=true`` and x86 CPUs
  without AVX2 use the earlier chain.
- Optimization: near the ``SetMemoryMax`` limit, a frame buffer released by shrinking the caches is reused before the
  unused buffers are freed. Before, all unused buffers were freed first, also those of the requested size, and a new
  one was allocated for every frame.
- Optimization: autoloading plugins: the function list ``$PluginFunctions$`` is published once at the end of the
  autoload instead of being saved again after each function. Its memory and time grew with the square of the number
  of functions (1332 names of a plugin set: 26 MB and 0.04 s, now 1 MB and 0.005 s). The list is the same.
- Optimization: Text and Subtitle(gdi=false): luma loops skip empty bitmap bytes, chroma visits only the set bits
  of the bitmap. About 20-35% quicker (19 lines of text, frame copies excluded) without halo and fading.
- Optimization: Subtitle (gdi=true) on subsampled formats and YUY2: the chroma mask rows are prepared once per rendered
  text, not on every frame over the full width. Same output; three Subtitles on 1080p YV12 0.44 -> 0.29 ms per frame.
- Optimization: Blur, Sharpen on planar formats: the vertical and horizontal passes run in one filter on strips of
  rows that stay in the cache. Same output, 2-2.5x quicker (4K 4:2:0 8 bit, one thread: 186 -> 450 fps).
- Optimization: Blur, Sharpen on planar formats: AVX2 32 bit float and AVX-512 8-32 bit code paths (float: FMA, up
  to 1 ulp off the C output). 4K 4:2:0 32 bit float, one thread: 108 -> 133 (AVX2) / 150 fps (AVX-512).
- Optimization: x86 SSE2 (no SSE4.1) emulation of unsigned 16 bit min/max (Limiter, Blur/Sharpen, 10-14 bit
  resizers) and the pack + clamp-to-limit in the MSVC SSE2 build of the C resizer: fewer instructions.
- Optimization: planar YUV <-> RGB conversions, C path (aarch64, no SIMD), exact 16 bit integer calculation: int32
  with the pivot of the SSE2/AVX2 paths instead of int64. GCC and Clang vectorize it now (Clang left it scalar,
  GCC used 2 lanes). Output is unchanged.
- Optimization: planar YUV <-> RGB conversions (4:4:4 to and from planar RGB), aarch64: NEON code instead of the
  compiler-vectorized C, 8-16 bit and 32 bit float, also with a bit depth change. Same output. Raspberry Pi 5, 1080p, one
  thread, fps: 8 bit 187 -> 359, 10 bit 172 -> 354, 16 bit YUV to RGB 171 -> 353, 10 to 8 bit 194 -> 234 (limited
  range RGB 188 -> 329).

Documentation
~~~~~~~~~~~~~
- ``LoadVFAPIPlugin`` (VFAPI/TMPGEnc import plugins, e.g. QTReader) is marked as removed everywhere: it is not part of
  AviSynth+. :doc:`Syntax <syntax/syntax>`, :doc:`Plugins <syntax/syntax_plugins>`,
  :doc:`Importing media <advancedtopics/importing_media>`, :doc:`Loading clips FAQ <faq/faq_loading_clips>`,
  :doc:`FAQ <faq/faq>`.
- New: :doc:`Full Windows release build (make_release.bat) <contributing/release_full_build>`: the release
  installers, files-only pack, PDB files and checksums in one run, with all dependencies (DevIL and its image
  libraries, SoundTouch, the DirectShow base classes) built from pinned sources; version bump and tagging order.
- New: :doc:`Cross-compiling for macOS on Windows <contributing/cross_macos>`: compile and link
  checks without a Mac, with llvm-mingw's clang, lld's Mach-O linker and Apple's SDK from the Command Line Tools
  (downloaded with your own Apple ID; ``helpers\extract_macos_sdk.py`` extracts it). Toolchain files
  ``avisynth-build-win\toolchains\clang-macos-arm64.cmake`` and ``clang-macos-x86_64.cmake``.
- New: ``build_release.bat`` builds macOS too (``BUILD_MACOS``): arm64 and x86_64 with the plugins
  (TimeStretch with static SoundTouch, ImageSeq with the static DevIL chain: ``makesoundtouch.bat``,
  ``makedevil.ps1 -Target macos-arm64 / macos-x86_64``), joined into a universal
  ``..._macOS_10.15+_universal-filesonly.tar.xz`` in the layout of the official macOS packages
  (``helpers\macho_lipo.py``, ``helpers\make_macos_package.py``), and the installer
  ``..._macOS_10.15+_universal.pkg`` in the structure of the official ones, without Apple's tools
  (``helpers\make_macos_pkg.py``: xar, Bom, cpio payload; the Bom checked against the official 3.7.5
  and 3.7.6 installers).
- New: ``make_release.bat`` (the release build) makes the macOS packages too: variants ``macos-arm64`` and
  ``macos-x86_64`` (on by default; they need Apple's SDK), checked like the Windows binaries (only system
  libraries, ``@rpath`` install names, minimum macOS, arm64 signature, the plugin folder), joined into
  ``<name>_macOS_10.15+_universal-filesonly.tar.xz`` (stage pack) and ``.pkg`` (stage installer), in the
  SHA-256 list. Fix: ``-Stages a,b`` / ``-Variants a,b`` through ``make_release.bat`` arrived as one name.
- :doc:`Resize <corefilters/resize>`: ``UserDefined2Resize`` links the external tool SincDownsizeCoeffs
  (by DTL), which computes ``b``, ``c`` and ``s`` from the downsize ratio and the overshoot of the source.
- New: :ref:`Script encoding (UTF-8 with BOM) <syntax-script-encoding>` in the syntax page: what a BOM script
  changes, before/after tables, notes for hosts and plugin authors. Updated for it:
  :doc:`Import <corefilters/import>`, :doc:`Eval and Import <syntax/syntax_internal_functions_control>`,
  :doc:`ScriptName, ScriptFile, ScriptDir <syntax/syntax_internal_functions_script>` (the ``Utf8`` variants are
  documented now), :doc:`API V14.2 <FilterSDK/FilterSDK>` and the :doc:`C API loader <FilterSDK/C_api>`
  (``has_at_least_v14_2``), :doc:`WriteFile <corefilters/write>` (``utf8``, and ``local``, documented now),
  :doc:`ConditionalReader <corefilters/conditionalreader>` (``utf8``, ``local``), the ``utf8`` parameter of
  :doc:`Compare <corefilters/compare>`, :doc:`SetLogParams <syntax/syntax_internal_functions_debug>`,
  :doc:`ImageWriter <corefilters/imagewriter>`, :doc:`ImageSource <corefilters/imagesource>`,
  :doc:`SuperEQ <corefilters/supereq>` and :doc:`DirectShowSource <corefilters/directshowsource>` (``logfile``).

Please report bugs at `github AviSynthPlus page`_ - or - `Doom9's AviSynth+
forum`_

.. _github AviSynthPlus page:
    https://github.com/AviSynth/AviSynthPlus
.. _Doom9's AviSynth+ forum:
    https://forum.doom9.org/showthread.php?t=181351
