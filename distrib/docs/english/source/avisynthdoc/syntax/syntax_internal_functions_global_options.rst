
AviSynth Syntax - Global options and resource control
=====================================================

Memory, CPU, cache directory and other global settings adjustments.

.. _setmemorymax:

SetMemoryMax
~~~~~~~~~~~~
::

    SetMemoryMax(int amount, int "type", int "index")

Sets the maximum memory (in MB) that AviSynth uses for its internal Video
Frame cache to the value of *amount*. Setting to zero just returns the current Memory Max value.

In Avisynth+ default Memory Max is 1024MB for 32 bits and 4096MB on the x64 version.
This limit is fine-tuned however if physical memory is low:

``DefaultMemoryMax = minimum(physical_memory / 4, secondary_memory_max_limit)``

The limit is a soft one. When a new frame would go over it, the frame caches give back
frames, least recently used caches first, but a cache keeps the frames it has been serving
lately. If every cache is down to those, memory goes over the limit: the frames a temporal
filter chain needs at the same time (TemporalSoften, QTGMC, MDegrain with ``Prefetch``) may
need more, and computing them again and again would be much slower. Before v3.7.7 the caches
started giving back frames at 85% of the limit already.

A cache grows only for a cycle of frames (a play loop, bookmarks) that can fit within the
limit: a loop longer than that cannot be kept anyway. In a GUI playing a long loop of 1080p
frames the cache keeps the loop where its frames are small enough, e.g. before the final
resize, and only what follows is computed again. Raise the limit when the whole loop should
be cached at its final size (*v3.7.7*).

``Type`` and ``index`` are additional arguments for devices such as GPUs.
Used to be used in Avisynth Neo, where Avisynth core was able to govern CUDA aware plugins
and their resources: memory usage could be managed individually for devices such as GPUs.

This special option was introduced in Neo, but is not used in ordinary Avisynth release.

.. describe:: int amount

    Device (including CPU) memory limit (MB) 

.. describe:: int type

    Device type. The following values are available:

    * ``DEV_TYPE_CPU``: CPU (default) 
    * ``DEV_TYPE_CUDA``: GPU 

.. describe:: int index

    Device number. Same as onCUDA device_index. Only 0 for DEV_TYPE_CPU. 

    Default value: 0 

Return value: Actual MemoryMax value set.

*Examples:*
::

    SetMemoryMax(16384)


.. _setcachemode:

SetCacheMode
~~~~~~~~~~~~
::

    SetCacheMode(int mode)

Fine tunes one detail of the internal video frame caching. Applies to the caches created after the call,
so put it at the top of the script.

Available values:

*   0 or ``CACHE_FAST_START``: default
*   1 or ``CACHE_OPTIMAL_SIZE``: a little less memory, a little more recalculation

The names come from an older cache design and no longer describe what the modes do. Both modes size
the caches the same way; they differ only in the case explained under "Caches below" further down.

**In short** (for users)

AviSynth keeps recently made frames in memory, so that a frame needed again does not have to be made
again. This happens on its own, for every filter, and needs no settings.

*   You almost never need ``SetCacheMode``. Leave it at the default.
*   The setting that matters is :ref:`SetMemoryMax <setmemorymax>`: the most memory the frames may use
    (4 GB by default on 64 bit). Lower it if AviSynth uses more memory than your computer can spare.
*   Frames you watch again are cached: a range played in a loop, bookmarks visited in turn, stepping back
    a few frames, two parts of the script reading the same source. Going back to them is quick.
*   A cache keeps only what pays off. Frames that are not watched again (normal playback, encoding)
    are not kept beyond what the filters need, so memory stays low.
*   Memory going up to the ``SetMemoryMax`` value is not a leak: AviSynth uses the allowed memory for
    frames you are likely to need again, and frees it when the script is closed.
*   The first frames after a jump are slower: the filters fill their caches at the new place. This is
    the cost of the work itself (a source filter seeking to a keyframe, a temporal filter reading its
    neighbours), not of the cache.

**How the frame caches size themselves** (3.7.7)

Every filter's cache starts empty and finds its size from the requests it sees. Nobody tells it how
many frames a temporal filter or a player will need again.

+-------------------+----------------------------------------------------------------------------------+
| Step              | What happens                                                                     |
+===================+==================================================================================+
| Ghost list        | Frames evicted (dropped) from the cache are remembered by number only, without   |
|                   | the picture, with how many times each was evicted.                               |
+-------------------+----------------------------------------------------------------------------------+
| Grow              | A request for a remembered frame (a ghost) means one more slot would have saved  |
|                   | the work: the cache grows by one. At most 32 slots are added this way in a row...|
+-------------------+----------------------------------------------------------------------------------+
| Proof             | ...unless the frames show steady reuse: a frame evicted at least twice comes     |
|                   | back, and the cache is catching up with it (it lacked no more slots than the     |
|                   | last time the frame came back) or is close to it (the frames fit in three times  |
|                   | the cache). Bookmarks visited in turn, a range played in a loop, random access in|
|                   | a range: growth goes on until the whole cycle fits. A range played again from    |
|                   | the start, each time further (play to 10 s, back to the start, play to 15 s,     |
|                   | ...), runs ahead of the cache: no proof, the cache stops at 32 slots instead of  |
|                   | filling the whole memory budget.                                                 |
+-------------------+----------------------------------------------------------------------------------+
| Proven slots      | A hit in one of the added slots proves that slot: two filters reading the same   |
|                   | source a few frames apart (TDecimate and a ChangeFPS in another ScriptClip       |
|                   | branch) keep their frames.                                                       |
+-------------------+----------------------------------------------------------------------------------+
| Budget            | A cycle is chased only if it can fit: a loop that does not fit is never hit, its |
|                   | slots would only push the other caches out. Cycles longer than 64 frames (play   |
|                   | loops, bookmarks, scrubbing) reserve the memory of the whole cycle, and all      |
|                   | reservations together may take half of SetMemoryMax. Half, because the cache     |
|                   | with the smallest frames can afford the longest cycle, and it is usually the one |
|                   | nearest the source, whose frames are the cheapest to make again. Up to 64 frames |
|                   | (a temporal radius, the read-ahead of a player, Prefetch) a cache may take as    |
|                   | much as the whole limit.                                                         |
+-------------------+----------------------------------------------------------------------------------+
| Shrink            | When for a while all hits come from the front of the cache, up to a quarter of   |
|                   | the slots is given back; a cache without any hit goes down to 0. A cache never   |
|                   | shrinks below the deepest slot that was ever hit: a script alternating between   |
|                   | branches keeps the frames of one branch while the other runs, for seconds or     |
|                   | minutes.                                                                         |
+-------------------+----------------------------------------------------------------------------------+
| Caches below      | When a cache grows to keep a frame, the caches below it in the same request do   |
|                   | not grow for it: one copy is enough. ``CACHE_FAST_START``: they still store it at|
|                   | their current size (temporal filters keep their neighbour frames).               |
|                   | ``CACHE_OPTIMAL_SIZE``: they do not store it. This is the only difference        |
|                   | between the two modes.                                                           |
+-------------------+----------------------------------------------------------------------------------+
| Memory limit      | Near the SetMemoryMax limit, the least recently used caches give slots back      |
|                   | first, but not the slots that served hits lately. The limit is soft: memory      |
|                   | goes over it only by what the frames being worked on need at the same time.      |
+-------------------+----------------------------------------------------------------------------------+

Before and after (QTGMC(Preset="Fast").Prefetch(8), last pass, ms per requested frame, process memory;
3.7.7 includes the Prefetch change):

+--------------------------------------------+---------------------------+---------------------------+
| Access pattern                             | 3.7.6                     | 3.7.7                     |
+============================================+===========================+===========================+
| AvsPmod, 30 bookmarks cycled 6 times       | 138 ms (never cached),    | 0 ms from the 3rd cycle,  |
|                                            | 550 MB                    | 284 MB                    |
+--------------------------------------------+---------------------------+---------------------------+
| AvsPmod, play 60 frames, step back, repeat | 4.5 ms, still growing,    | 0.06 ms from the 4th pass,|
|                                            | 2429 MB                   | 410 MB                    |
+--------------------------------------------+---------------------------+---------------------------+
| Player reading 28 frames ahead             | 0.25 ms, 3325 MB          | 0.16 ms, 339 MB           |
+--------------------------------------------+---------------------------+---------------------------+
| Encoding 1000 frames (total time)          | 7655 ms, 413 MB           | 5639 ms, 301 MB           |
+--------------------------------------------+---------------------------+---------------------------+

Playing a range again from the start, each time further (1080p and 4K resizes, ``Prefetch(4)``; play to
10 s, back to the start, then to 15, 20 and 25 s): 3.7.5 490 MB; 3.7.7 test builds up to r5164 filled the
whole 4 GB budget with one cache that gave no hits afterwards; now 600-950 MB (doom9 p=2053614).

Two filters reading one source a few frames apart, in branches alternating every 5 seconds
(``ScriptClip`` returning ``TDecimate()`` or ``ChangeFPS(24000,1001)`` of a 1080p H.264
LWLibavVideoSource, 2400 frames played linearly): 3.7.6 218 s (a backward seek of the source for
nearly every frame of the ChangeFPS branch), 3.7.7 8.9 s, 3.7.5 10.5 s (same run).

From 3.6.1 to 3.7.6 ``CACHE_OPTIMAL_SIZE`` stopped lower caches from storing only after a cache grew;
``CACHE_FAST_START`` let every cache in the chain grow for the same frame. Since 3.7.7 the lower
caches do not grow in either mode, the mode only decides whether they store the frame.


.. _setmaxcpu:


SetMaxCPU
~~~~~~~~~
::

    SetMaxCPU([string feature1, string feature2, ...])

A debug control method. Processor specific (Intel/AMD x86 and ARM64).

Limits the CPU capabilities which AviSynth reports to its core and thus for external plugins and filters
through :ref:`env->GetCPUFlags <cplusplus_getcpuflags>` or :ref:`env->GetCPUFlagsEx <cplusplus_getcpuflags>`.

Available values (**Intel** CPU features):

*   ``""`` or ``"none"`` for zero SIMD support, no processor flags are reported
*   ``"mmx"``, ``"sse"``, ``"sse2"``, ``"sse3"``, ``"ssse3"``, ``"sse4"`` or ``"sse4.1"``,
    ``"sse4.2"``, ``"avx"``, ``"avx2"``, ``"avx512base"``, ``"avx512fast"`` 

Available values (**ARM64** (aarch64) CPU features):

*   ``""`` or ``"none"`` for zero SIMD support, no processor flags are reported
*   ``"neon"``, ``"dotprod"``, ``"sve2"``, ``"i8mm"``, ``"sve2.1"``

    ARM features do not form a strict level hierarchy like the x86 ones: e.g. i8mm may be present or
    not at different architecture levels. As a limit, ``"dotprod"`` switches off sve2 and sve2.1,
    ``"sve2"`` switches off sve2.1; i8mm is independent of them, only the ``"neon"`` (NEON without
    extensions) and ``"none"`` limits switch it off. Use ``"i8mm-"`` or ``"i8mm+"`` to control it.

Parameters are case insensitive. 

* Processor options w/o any modifier will limit the CPU flag report to at most the processor level.
* When "feature" is ended by '+', relevant processor feature flag will be switched on
* When "feature" is ended by '-', relevant processor feature flag will be removed.
* A limit only switches features off, it never adds one: e.g. ``SetMaxCPU("avx512fast")`` on a CPU
  without the Ice Lake features keeps reporting what the CPU has.
* '+' adds the flag unconditionally, also when the CPU does not report it (this is how
  ``"avx512base+"`` enables AVX-512 on older CPUs). Use it only for features the processor really has,
  or the SIMD code will crash with an illegal instruction.

The limit applies to the current script environment until it is deleted. A new environment (e.g. a
script reload in an editor or VirtualDub, when it creates a new one) starts from the real CPU flags again
(since 3.7.6; before, the limit stayed until the AviSynth DLL was unloaded). Each SetMaxCPU call works on
the flags as they are at that point, already limited by an earlier call: within the same environment a
limit cannot be lifted by a higher limit (``SetMaxCPU("none")`` then ``SetMaxCPU("avx2")`` keeps plain C),
only individual features can be added back with '+'. 

Notes:
* ``"avx2"`` triggers FMA3 flag as well.
* ``"avx512base"`` enables all AVX-512 base features, as a group (F, CD, BW, DQ, VL).
* ``"avx512fast"`` enables all Ice Lake AVX-512 features, as a group (VNNI, VBMI, VBMI2, BITALG, VPOPCNTDQ) without 
the Avisynth-irrelevant and AVX10 not-required cryptographic flags (VAES, VPCLMULQDQ, GFNI).
* The cryptographic flags (VAES, VPCLMULQDQ, GFNI) are not vital for Avisynth algorithms, they are only checked for
distinguishing the Ice Lake generation from the earlier Skylake-X and Cascade Lake (slow AVX-512) server processors.

Multiple options can be put in a comma separated list. They will evaluate in that order. 

The ``"avx512base"`` and ``"avx512fast"`` cover a group of feature flags. Internal Avisynth+ codes test for 
``CPUF_AVX512_BASE`` and ``CPUF_AVX512_FAST`` in internal AVX-512 optimized paths.

.. note::

    **Usability of AVX-512 and Throttling**

    While AVX-512 features were first introduced with Skylake-SP (Intel Xeon), the earliest client CPUs
    to implement a *truly usable* 512-bit wide vector unit were **Ice Lake (10th Generation Mobile) and 
    Rocket Lake (11th Generation Desktop)**. These later microarchitectures significantly reduced the severe 
    clock-speed throttling penalty and the voltage/frequency impact (AVX-512 down-binning) that plagued 
    earlier implementations.

    For this reason, high-performance projects like **FFmpeg** often use feature checks similar to ``"avx512fast"`` 
    (CPU flag ICL - Ice Lake in their naming) to classify a processor as having "good" or "usable" AVX-512 support. 
    Compiling and testing code solely with ``"avx512base"`` (which often only implies first-generation AVX-512) can 
    lead to **misleadingly poor performance** due to aggressive clock throttling on older hardware.

    Developers should generally use the ``"avx512fast"`` group for realistic performance testing of 512-bit code paths.
    
    Users, who have AVX512 Base level CPU but "Fast" is not fulfilled, must manually enable the Base features,
    despite that the individual flags (F, CD, BW, DQ, VL) may exist.


*Examples:*
::

    SetMaxCPU("SSE2") #reports at most SSE2 processor (even if AVX2 is available)
    SetMaxCPU("avx,sse4.1-") #limits to avx but explicitely removes reporting sse4.1 support
    SetMaxCPU("none,avx2+") #limits to plain C, then switches on AVX2-only support
    SetMaxCPU("avx512base+") # Forcibly switches on AVX512 Base support, for users of old AVX512 CPU.

OnCPU
~~~~~

OnCPU/OnCUDA (collectively called OnDevice)

Since 3.6 Avisynth Neo features were backported to Avisynth+. 
Such as supporting "devices", like CPU and CUDA and the data transfer between them.

Neo has rewritten some internal and external plugins to CUDA processing.
CUDA support needs special build, still experimental after v3.7. 
Avisynth itself does not process in CUDA, even not in such builds, just
provides the framework work such plugins.

If all are valid, the chain will be as follows.

Upstream → Upstream cache → Thread → Transfer → Downstream cache → Downstream → is 
the flow of frame data (reverse of GetFrame call direction)

Number of prefetch frames

*   0: Synchronous call without all cache
*   1: Synchronous call, but only transfer is read ahead and executed asynchronously. Downstream cache is enabled.
*   2 or more: Pre-read upstream processing using threads. Both upstream and downstream caches are valid. 

The number of upstream threads is fixed at 1 thread when prefetch = 2 or more, and 
the number of prefetches is fixed at 2. The downstream look-ahead number is set to the specified prefetch sheet.

::

    OnCPU(clip, int "num_prefetch") 

.. describe:: clip

    This clip is processed by the CPU. In other words, the processing before this is processed by the CPU. 

.. describe:: int num_prefetch

    Here you specify the number of frames to prefetch. About 2 will give you enough performance. 
    Unlike Prefetch, it has only one thread because it is a prefetch for parallelizing processing on the GPU and CPU. 

    default: 0 

If 0 is specified, it will be a synchronous call without using threads.

OnCUDA
~~~~~~
::

    OnCUDA(clip, int "num_prefetch", int "device_index")

.. describe:: clip

    This clip is processed by CUDA. In other words, the processing before this is processed by CUDA.
    A filter that does not support CUDA processing will result in an error. (answering a specific ScriptEnvironment request)

    Currently, internal filters are rarely (=not) supported, so you can only use external filters that are specially made.

.. describe:: int  num_prefetch =

    Same as OnCPU prefetch. Here you specify the number of frames to prefetch. About 2 will give you enough performance.
    Unlike Prefetch, it has only one thread because it is a prefetch for parallelizing processing on the GPU and CPU. 

    default: 0 

.. describe:: int  device_index =

    Specifies the GPU to run. If you have only one GPU, you can only use 0. 
    If you have two GPUs, you can specify 0 or 1. There is no limit on the number. 

    default: 0 


Of course, valid only on Avisynth+ built with CUDA option and works if the system has proper device and driver combination. 

SetWorkingDir
~~~~~~~~~~~~~
::

    SetWorkingDir(path)

Sets the default directory for AviSynth to the *path* argument. This is
primarily for easy loading of source clips, :doc:`importing <../corefilters/import>` scripts, etc. It
does not affect plugins' autoloading.

Return value is 0 if successful, -1 otherwise.

*Examples:*
::

    SetWorkingDir("c:\my_presets")
    AviSource("border_mask.avi")  # this loads c:\my_presets\border_mask.avi

SetPlanarLegacyAlignment
~~~~~~~~~~~~~~~~~~~~~~~~
::

    SetPlanarLegacyAlignment(mode)

Set alignment mode for `planar`_ frames. *mode* can either be true or false.
Some older (?pre 2005?) :doc:`plugins <../externalplugins>` illegally assume the layout of video frames in memory.
This special filter forces the memory layout of planar frames to be
compatible with prior versions of AviSynth. The filter works on the
GetFrame() call stack, so it effects filters **before** it in the script.

*Examples:*
::

    Example - Using an older version of Mpeg2Source() (1.10 or older):

    LoadPlugin("...\Mpeg2Decode.dll")
    Mpeg2Source("test.d2v")         # A plugin that illegally assumes the layout of memory
    SetPlanarLegacyAlignment(true)  # Set legacy memory alignment for prior statements
    ConvertToYUY2()     # Statements through to the end of the script have
    ...                             # advanced memory alignment.

Global variables OPT_xx
~~~~~~~~~~~~~~~~~~~~~~~

OPT_AllowFloatAudio
-------------------
::

    global OPT_AllowFloatAudio = true ## default false

Float audio is converted to 16 bit when frameserving through ACM, unless ``OPT_AllowFloatAudio``
is set to true (this option enables ``WAVE_FORMAT_IEEE_FLOAT`` audio output). 
In that case the audio is kept as it is. When accessing AviSynth directly (like MeGUI, BeHappy 
or ffmpeg do for example), there is no automatic conversion. 

The automatic conversion is done for clients that cannot handle Float audio (in the old days 
most of them couldn't).

Note: conversion takes place after the script processing is finished. Float audio is always allowed 
within the script.


OPT_UseWaveExtensible
---------------------
::

    global OPT_UseWaveExtensible = true ## default false

This option enables ``WAVE_FORMAT_EXTENSIBLE`` audio output. The default is
``WAVE_FORMAT_EX``.

*Note:*

Note: The default DirectShow component for .AVS files, "AVI/WAV File Source", 
does not correctly implement WAVE_FORMAT_EXTENSIBLE processing, so many application may not be 
able to detect the audio track. There are third party DirectShow readers that do work correctly. 
Intermediate work files written using the AVIFile interface for later DirectShow processing 
will work correctly if they use the DirectShow "File Source (async)" component or equivalent. 


OPT_dwChannelMask
-----------------
::

    global OPT_dwChannelMask(int v)   v2.60 

This option enables you to set ChannelMask.
It overrides WAVEFORMATEXTENSIBLE.dwChannelMask which is set according to this table:

When using these OPT, only VfW clients are affected, but not others such as ffmpeg.
Since Avisynth+ 3.7.3 audio channel masks are part of the system.

::

    0x00004, // 1   -- -- Cf
    0x00003, // 2   Lf Rf
    0x00007, // 3   Lf Rf Cf
    0x00033, // 4   Lf Rf -- -- Lr Rr
    0x00037, // 5   Lf Rf Cf -- Lr Rr
    0x0003F, // 5.1 Lf Rf Cf Sw Lr Rr
    0x0013F, // 6.1 Lf Rf Cf Sw Lr Rr -- -- Cr
    0x0063F, // 7.1 Lf Rf Cf Sw Lr Rr -- -- -- Ls Rs

OPT_AVIPadScanlines
-------------------
::

    global OPT_AVIPadScanlines = true ## default false   v2.60 

This option enables DWORD aligned planar padding. Default is packed aligned planar padding.
See memory alignment used in the AVIFile output emulation.

http://avisynth.nl/index.php/AVIFile_output_emulation

OPT_VDubPlanarHack
------------------
::

    global OPT_VDubPlanarHack = true ## default false   v2.60 

This option enables flipped YV24 and YV16 chroma planes. This is an hack for
early versions of Virtualdub with YV24/YV16 support.

OPT_Enable_V210
---------------
::

    global OPT_Enable_V210 = true ## default false   AVS+ 

When enabled, for 10bit YUV422, frameserve interleaved V210 instead of planar P210. (VfW) 

VfW here means Video For Windows clients such as VirtualDub.

When using these OPTs, only VfW clients are affected, but not others such as ffmpeg.


OPT_Enable_Y3_10_10
-------------------
::

    global OPT_Enable_Y3_10_10 = true ## default false   AVS+ 

When enabled, for 10bit YUV422, set the FourCC to ``Y3[10][10]`` ('Y', '3', 10, 10) instead of P210 ('P', '2', '1', '0'). (VfW)

OPT_Enable_Y3_10_16
-------------------
::

    global OPT_Enable_Y3_10_16 = true ## default false   AVS+ 

When enabled, for 16bit YUV422 ``Y3[10][16]`` is used instead of P216 (VfW)

OPT_Enable_b64a
---------------
::

    global OPT_Enable_b64a = true ## default false   AVS+ 

Use ``b64a`` instead of ``BRA[64]`` (VfW) 

OPT_Enable_PlanarToPackedRGB
----------------------------
::

    global OPT_Enable_PlanarToPackedRGB = true ## default false   AVS+ 

Convert Planar RGB to packed RGB (VfW) 

*   Planar RGB 8, 10, 12, 14 and 16 bits are reported as ``G3[0][8]``, ``G3[0][10]``, ``G3[0][12]``, ``G3[0][14]`` and ``G3[0][16]`` fourCC codes 
*   Planar RGBA 8, 10, 12, 14 and 16 bits are reported as ``G4[0][8]``, ``G4[0][10]``, ``G4[0][12]``, ``G4[0][14]`` and ``G4[0][16]`` 

When these FourCC codes are not handled through VfW, use ``OPT_Enable_PlanarToPackedRGB=true``. 

Avisynth+ will convert the clip from planar to RGB64 (packed 16bit RGB) and will negotiate this format instead


Changelog
~~~~~~~~~
+----------------+------------------------------------------------------------+
| Version        | Changes                                                    |
+================+============================================================+
| Avisynth 3.7.7 | "SetCacheMode": new frame cache sizing, see above;         |
|                | ``CACHE_OPTIMAL_SIZE`` now means "lower caches do not      |
|                | store a frame an upper cache keeps"                        |
+----------------+------------------------------------------------------------+
| Avisynth 3.7.6 | Add "avx512base" and "avx512cli" to SetMaxCPU              |
+----------------+------------------------------------------------------------+
| Avisynth 3.6.1 | | Added "SetCacheMode" (Neo addition)                      |
|                | | Added "SetMemoryMax" type and index options              |
+----------------+------------------------------------------------------------+
| Avisynth 3.6.0 | Added "SetMaxCPU"                                          |
+----------------+------------------------------------------------------------+

--------

Back to :doc:`Internal functions <syntax_internal_functions>`.


$Date: 2025-12-14 21:02:00 $

.. _planar: http://avisynth.nl/index.php/Planar
.. _memory alignment used in the AVIFile output emulation (not yet written):
    http://avisynth.nl/index.php/AVIFile_output_emulation
