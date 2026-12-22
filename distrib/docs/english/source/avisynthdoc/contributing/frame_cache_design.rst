AviSynth+ frame cache: design and history
=========================================

How the frame caches size themselves and behave at the ``SetMemoryMax`` limit, how the design got
here, and what was tried and dropped. It is for those working on ``avs_core/core/cache.cpp``,
``LruCache.h`` and the memory handling in ``avisynth.cpp``. The code is the reference; this page keeps the
reasons and the dead ends the code cannot show. Measurements and raw outputs are in
``helper/cache_harness/README.md`` and ``helper/cache_harness/results/``.

Written 2026-12-09, after the 3.7.7 memory-limit work.

The 3.7.7 cache work (November and December 2026) was done with AI assistance (Claude Code). The AI wrote the
test harness, the request-pattern replays and the experiment switches, built the variants and ran the A/B
matrices, often unattended overnight. That hugely sped up the prototyping: many ideas could be tried over many
cases in a fraction of the testing time this needed before. The ideas were still judged by the measurements, and
several came from the developer, or were turned down by the developer.

.. contents:: Table of contents
    :local:

The parts
---------

AvsCache (``cache.cpp``)
    One per filter instance, in front of its ``GetFrame``. It holds an LruCache of frames, answers the cache
    hints, and passes the memory budget to the lookup.

LruCache (``LruCache.h``)
    The self-sizing frame store: the main LRU list plus a ghost list of evicted frame numbers. The sizing rules
    are in the class comment.

ScriptEnvironment memory handling (``avisynth.cpp``)
    - ``GetNewFrame``: reuses a free buffer, allocates under the limit, or calls ``ShrinkCache`` first.
    - ``ShrinkCache``: takes slots from the caches, least recently used first.
    - ``MC_NodAndExpandCache``: lets a cache grow, taking a slot from an old cache at the limit.
    - ``CacheRegistry``: every cache, least recently used first.
    - ``FrontCache``: the cache registered last (the script's output, or a GUI's display clip).

Prefetcher (``Prefetcher.cpp``)
    Worker threads compute frames ahead of a locked step. They create frames in flight that no cache counts,
    and their requests reorder what the caches see.

SetMemoryMax
    Default: physical memory / 4, at most 4096 MB on x64. It is a **soft** limit. A temporal chain
    (TemporalSoften, QTGMC, MDegrain) with ``Prefetch(8)`` needs its frame window for every thread at the same
    time; at 8K that alone can be more than 2 GB. Holding a hard limit there means computing the same
    neighbours again and again.

Era 1: the AviSynth+ MT cache (2014 to 3.7.5)
---------------------------------------------

pylorak's design (AviSynth+ MT, 2014) worked for years, because most use is encoding, where every cache needs
only a few slots:

- Self-tuning LRU: a request for a frame found in the ghost list (evicted before) adds one slot
  (``ghosted > 0``).
- ``FrontCache`` is kept out of ``CacheRegistry`` (b107a2a9, 2014-01-01, first in 3.4.0): the output cache is
  never shrunk.
- ``GetNewFrame`` keeps a 15% reserve: shrinking starts at 85% of ``SetMemoryMax``. ``ShrinkCache`` takes one
  slot from *every* cache for each allocation.

Known quirks of that era, most of them found only later:

- **#270 (Bob + Merge) and #379 (play, then step back).** Every frame comes back once after its eviction, so the
  caches grew without limit (N/2 slots for #270, about 3.5 GB for #379) and gained no hits. Big caches also made
  the linear lookup slow: 6x at 20000 frames.
- **Prefetcher pattern lock** (732cbf32, 2014). The unlocked branch compared ``Pattern`` but never stored it.
  From a cold start only step +1 locked; step 2, step 4 and backward kept prefetching n+1, which was wasted.
- **SetCacheMode: CACHE_FAST_START / CACHE_OPTIMAL_SIZE** (3.6.1 to 3.7.6). When one cache grows to keep a
  frame, the caches below it in the same request need not keep another copy. CACHE_FAST_START (the default) was
  meant to let them store the frame at their size but not grow for it; it let the whole chain grow, so the same
  cycle was held at every level. CACHE_OPTIMAL_SIZE was meant to stop them storing it; it did so only after a
  growth had already happened.
- **MC_NodAndExpandCache** (since AviSynth+ MT, 2014). Near the limit, a growing cache takes one slot from the
  least recently used cache: that cache's limit is set to its size - 1. The code read the size of the growing
  cache instead (``cache->`` instead of ``old_cache->``), so the other cache's limit became the growing cache's
  size - 1. It shrank far too much when the growing cache was smaller, or not at all when it was bigger.
- **At the limit,** every allocation shrank every cache, freed buffers and allocated again: thrashing. It was
  hidden as long as the exempt output cache could hold the whole working set, past the limit.

3.7.6: one threshold up (ghosted > 1)
-------------------------------------

b2f41d8a raised the growth trigger to "evicted at least twice". It fixed #270 and #379, but a single per-frame
threshold cannot tell the cases apart, and it broke others:

- **AvsPmod bookmarks (gispos).** 10 or more bookmarks on QTGMC were computed again on every visit: 130 ms per
  jump, never cached.
- **ScriptClip TDecimate / ChangeFPS (doom9 p=2053022).** Two branches read the same source 10-20 frames
  apart, and every ChangeFPS request decoded again: 218 s against 10 s in 3.7.5.
- **Subtitle, Text and other in-place filters.** A frame-0 read at load time made the caches in front of them
  grow to one slot that never shrank. The second reference to each frame forced a copy of the whole frame:
  3x slower.

3.7.7, part 1: benefit-limited growth (November 2026)
-----------------------------------------------------

This was "rule 2" in the harness; it is now the only code. The changelog entry "Frame cache sizing" has the
user-facing view.

Unproven growth
    A ghost hit (evicted at least once) adds a slot, but at most 32 in a row. A ghost hit with
    ``ghosted >= 2`` (steady reuse, a cycle) resets that budget, and a hit in an unproven slot proves the slot.
    Bookmarks and play loops are cached whole; #270 and #379 stop after 32 slots.

Shrink window
    Over max(64, 4 x capacity) *misses* the deepest hit position is noted. If all hits came from the front, up
    to a quarter of the slots are given back; a window without any hit goes down to 0 (this fixed Subtitle).
    The window counts misses: counted in lookups, the front hits of a read-ahead hid the deep ones.

proven_depth
    A shrink never goes below the deepest slot that has ever served a hit. A ScriptClip branch used for 5 s
    out of every 60 s keeps its slots (flossy_cake, doom9 p=2053179: 18-20 ms -> 4.5 ms per frame after each
    switch).

Growth suppression
    When a cache grows for a frame, the caches below it in the same request do not grow for it.
    ``CACHE_FAST_START`` (the default) still stores the frame at the current size; ``CACHE_OPTIMAL_SIZE`` does
    not store it. One copy of a cycle is kept, not one per level.

Prefetcher mode 7
    The pattern is stored, so any constant step locks. No prefetch while unlocked, except right after a short
    jump. The raw step is used, so a second output asking for frame n again is not a jump. The cost: random
    access on a *short* clip lost, where idle threads used to precompute most of the clip by accident. No
    per-Prefetcher signal tells it apart from random access on a long clip, where those prefetches are pure
    waste.

Per-thread call state (gispos, doom9 p=2053182)
    A clip created on one host thread while another thread was inside a frame request got no caches.

Results: QTGMC bookmarks 130 ms per jump -> 0 ms from the 3rd cycle; #379 2.4 GB and growing -> 410 MB, cached;
MPC-HC read-ahead 3.3 GB -> 340 MB; encoding 7.7 s -> 5.6 s; MDegrain backward 4x quicker; MP_Pipeline random
access over the network 7x fewer frames transferred.

**First memory-limit attempt (2026-11-22).** Five ways to enforce the limit were tried and dropped:

- size-aware shrinking;
- no growth over the 85% mark;
- a cliff guard;
- ``CACHE_WINDOW`` as a minimum capacity;
- ``FrontCache`` made shrinkable.

All of them collapsed the caches at ``SetMemoryMax(2048)`` with 8K read-ahead: 95-179 s per pass instead of
11 s. The conclusion then was "keep the limit soft, no gate". Its premise was **wrong**: in every one of those
runs the output cache was still exempt and held 5.2 GB. "The old code is fast at 2 GB" only meant "the old code
ignores 2 GB".

3.7.7, part 2: the gispos freeze (December 2026)
------------------------------------------------

The report: an AvsPmod timeline loop of 800 frames on
``QTGMC(Preset="Fast", FPSDivisor=2).Spline36Resize(1920,1080).Prefetch(4)`` froze from the 3rd round:

- default limit: 467 ms per frame at 6.4 GB;
- ``SetMemoryMax(1024)``: 848 ms, also at 6.4 GB.

gispos asked for no more caching past the limit, but without neutering the cache. The hard constraint: the
limit stays soft, for the temporal windows.

Causes, and the steps that fixed them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **FrontCache was exempt.** In AvsPmod it is the RGB32 display clip, the biggest frames. It grew to
   800 x 8.3 MB while every other cache, QTGMC's temporal ones included, was cut to 0, and each frame went
   through the whole chain about 2400 times. ``FrontCache`` is in ``CacheRegistry`` now, as its most recently
   used entry. This alone stopped the freeze (13 ms per frame) but left churn. It also took the 8K 2 GB
   read-ahead from 23 s to 525 s: that case had been fast only because of the exempt cache.
2. **Growth for a loop that can never fit.** Every frame of an 800-frame loop is a ghost hit, which counts as
   proof of reuse. The cache grew a slot per frame and the pressure took it back. But LRU on a cycle longer
   than the capacity hits **nothing**. Now a ghost entry records when the frame was evicted, so a ghost hit
   tells how many slots the frame would have needed. The cache grows only if that many frames of its size fit
   the budget. Short cycles (16 frames or less: temporal windows) always grow, which keeps the limit soft.
3. **Pressure floor.** ``ShrinkCache`` and ``MC_NodAndExpandCache`` do not take a cache below its working set:
   the deepest hit of the current and the previous shrink window. 8K 2 GB AvsPmod: 2745 -> 422 child calls.
4. **Shrink only what is needed.** One slot from every cache per allocation meant dozens of frames freed for
   one request. Slots now go least recently used first, and only until the requested size is covered.

With steps 1-4: gispos 2.9 ms per frame at 2.5 GB with the default limit, and 3.3 ms at 680 MB with 1 GB. At
1 GB the loop is held at QTGMC's 720x576 output; only the resize is computed again.

The growth budget
~~~~~~~~~~~~~~~~~

How many frames may a cycle take? Tried in this order:

1. The free headroom. Wrong: it feeds back on the state it changes. 8K 4 GB read-ahead 17 s -> 71 s.
2. Half of the limit. Too small: gispos at 1 GB 3.3 ms -> 12.6 ms.
3. 85% of the limit. Right for gispos.
4. The whole limit. 8K 6000 MB read-ahead missed every round at 85% (a loop of about 107 frames against a
   budget of about 102 slots). At 100%: 20.9 s -> 17.5 s; 2 GB 101 s -> 22 s.

Objection (the user): 85% -> 100% only moves the cliff. Set the limit to 5300 MB and the 100% budget is
106 slots for the same 107-frame loop. A percentage chosen so that one loop fits is tuning to one case.

So the cliff was placed on the loop (5300 MB and 5500 MB), and there were still 200-260 recomputes per round.
That test found the real fault:

- ``GetNewFrame`` started shrinking at **85%**, while growth was allowed up to **100%**.
- A loop in between grew and was cut back on every round: a contested band, with two rules pulling in opposite
  directions.
- The old build hid it, because its exempt output cache ignored the 85% mark.

The final form:

- **One mark.** The pressure start and the growth budget are both ``memory_max x AvsCache::PressureMark()``,
  which is 1.0: the limit itself. There is no 15% reserve any more.
- **The growth need is the LRU stack distance:** the capacity at eviction plus the misses since then. Evictions
  caused by a shrink do not count, so pressure cannot make a cycle look longer than it is.

Final results
~~~~~~~~~~~~~

8K, ``Prefetch(8)``, MPC-HC read-ahead (28 frames):

.. list-table::
    :header-rows: 1
    :widths: auto

    * - Limit
      - Old build
      - 3.7.7
    * - SetMemoryMax(6000)
      - 14.4 s
      - 14.1 s, 5.9 GB
    * - SetMemoryMax(5300), cliff on the loop
      - 17.7 s
      - 17.6 s, 5.4 GB
    * - SetMemoryMax(2048)
      - 23 s at 5.2 GB
      - 22-24 s at 3.3-3.6 GB

gispos's 800-frame loop, per frame:

.. list-table::
    :header-rows: 1
    :widths: auto

    * - Limit
      - Old build
      - 3.7.7
    * - default (4 GB)
      - 467 ms, 6.4 GB
      - 2.9 ms, 2.5 GB
    * - SetMemoryMax(1024)
      - 848 ms, 6.4 GB
      - 3.3 ms, 680 MB
    * - SetMemoryMax(8000)
      - 12 ms, 6.8 GB
      - 3.9 ms, 8.0 GB

The full matrix (bookmarks, #270, #379, encodes, QTGMC, MDegrain, Srestore, the flossy_cake ScriptClip cases on a
10 minute clip) and the regression set are equal or better.

3.7.7, part 3: steady means catching up (December 2026)
--------------------------------------------------------

flossy_cake (doom9 p=2053614) played a range again from the start, each time further: to 10 s, back to the
start, to 15 s, to 20 s, to 25 s. The script was ColorBarsHD with 1080p/4K resizes and ``Prefetch(4)``. Memory
went to 4 GB; 3.7.5 stayed at 490 MB. One cache, the 1080p one below Prefetch, grew to 607 slots (3.8 GB):

- On the second replay every frame had been evicted twice, so it counted as steady reuse and lifted the
  32-slot unproven limit.
- The cycle (600 frames) fit the budget (4096 MB / 6.2 MB = 660 slots), so it was chased.
- After the range outgrew the cache (749 frames) it got no hits, but ``proven_depth`` kept all 607 slots.

The rule now: a ghost hit with ``ghosted >= 2`` proves steady reuse only if the cache is **catching up** (the
gap, ``needed - capacity``, is not larger than at the key's previous ghost hit, tolerance max(16, 1/8)) or is
**close** (gap <= 2 x capacity). ``last_gap`` is kept in the ghost entry and in ``LruEntry``.

Tried first, against the full matrix:

- **Same distance as last time:** fixed the case, but mpp scrub (random chunks of a 240-frame range) went
  from 408 to 505 source requests: random revisits never repeat their distance.
- **No later than last time:** the same. A ghost hit always comes from beyond the capacity, so in a growing
  cache its distance grows anyway (selection effect). The gap removes that bias.
- **Catching up only:** right, but a proof needs two ghost hits of the same key; scrub, MPC-HC read-ahead
  and bookmarks took one round longer (+26..42 source requests). "Close" proves short cycles at their first
  repeat.
- **Close only:** no history, but a constant 400-frame loop was never cached (stuck at 40 slots).

Results: the replay case 600-950 MB, every matrix case equal to the rule before (source requests), a
400-frame loop cached from the 4th round, monkey seeking (150 random jumps) equal or a little better.

3.7.7, part 4: half of the memory limit (December 2026)
-------------------------------------------------------

flossy_cake (doom9 p=2053630) played the same range a few rounds further: to 10, 15, 20, 25, 30, 35, 40 s, back
to the start each time. From the 30 s round memory went to 4 GB again (r5173; 3.7.5 452 MB). This time it was
cache 8, the 1288x720 output of ``Subtitle`` right after ``ColorBarsHD`` (2.8 MB frames), not the 1080p one:

- The catching-up rule held it back for three rounds. Then its unproven growth (32 slots at a time, reset by the
  hits it got) outgrew the 150 frames each round added, so its gap shrank and it was proven: 644 slots after
  the 30 s round, 1206 at the end, 3.5 GB.
- It got hits (907 in the 40 s round), but each saves only ColorBarsHD + Subtitle; the six resizes above it
  run anyway: 18-19 ms per frame with 0.5 GB or 3.9 GB.
- The 1080p caches could not afford the range (6.2 MB frames), the 720p one could: the cache with the smallest
  frames affords the longest cycle, and that is usually the one nearest the source, the cheapest to recompute.

Tried first: a proof also needs the slots added since the key's previous ghost hit to have brought it closer
(gap + grown/2 <= last_gap + tolerance). No change: within one round the cache really did catch up.

Steps on the way, each one tested with more patterns (``helper/cache_harness/abuse``):

1. **Half of the limit for each cache.** Shares 1/2, 1/4, 1/8 gave 499, 504, 427 MB on the replay case. But two
   branches, each with a cache that could afford the cycle, take a half each: two sources, each brought to 4K and
   stacked, a 600-frame loop: 4.1 GB.
2. **Also a ceiling for all frames together:** grow only while ``Device::memory_used`` plus one frame is within the
   half. Passed the matrix, and was wrong in four ways:

   - ``memory_used`` has the frames in flight in it: gispos's loop at 1 GB stopped half-way and was never cached
     (3.3 -> 9.4 ms per frame). 8K at 2 GB with read-ahead: 21-26 s -> not finished in 100 s, 3 of 3 runs.
   - It has the free buffers in it, which go back only under pressure: after a long scrub no loop was ever cached
     again.
   - One frame at a time does not ask whether the rest fits: both branches stopped half-way, 515 MB without a hit.
   - A gap of up to 16 slots was exempt at any capacity: a loop whose end moves out a few frames each time went up
     to the whole limit, slot by slot.
3. **A reservation for every cycle over 16 frames.** Fixed these, but at 8K and 2 GB a player's read-ahead (28) with
   Prefetch(8) needs 40-50 frames, more than the half: 86 s, 92 s, over 100 s.

The rule now (``LruCache::Affordable``):

- **Up to WINDOW_SLOTS (64): a working window**, frames needed at about the same time (temporal radius, read-ahead,
  Prefetch). As before part 4: up to the frames that the whole limit holds, and always 16 slots more than now.
- **Longer: a cycle.** The cache reserves the bytes of the whole cycle in ``Device::long_cycles``. All reservations
  together may take ``1 / LONG_CYCLE_SHARE`` (half) of the limit; a cycle that does not fit beside the others is not
  started. A closed shrink window sets the reservation to what the cache really holds, so a cycle given up does not
  block the others.

The counter is written only when a growth is decided, not on every request. It does not depend on the frames in
flight or on what is free, so the decision does not feed back on the memory state (see the design rules below).

Tried and dropped
-----------------

.. list-table::
    :header-rows: 1
    :widths: 25 15 25 35

    * - Idea
      - From
      - Result
      - Why it failed
    * - Enforce the limit: no growth over 85%, size-aware shrinking, cliff guard
      - 2026-11-22
      - 2 GB read-ahead 11 s -> 95-179 s
      - The frames in flight exceed the limit; enforcing it starves the temporal caches.
    * - Free headroom as the growth budget
      - 2026-12-08
      - 8K 4 GB 17 s -> 71 s
      - Feedback: the headroom depends on the state the decision creates.
    * - Half of the limit as the budget of every cycle (part 4 has it for the long ones only)
      - 2026-12-08
      - gispos 1 GB 3.3 ms -> 12.6 ms
      - Arbitrary, and too small for a loop that does fit.
    * - 85% or 100% budget alone
      - 2026-12-08
      - moves the cliff, does not remove it
      - Tuning to one loop length; the real fault was the two marks.
    * - Partial caching: a hash-selected fixed part of a loop too long to fit, up to half of the budget
      - discussion of chaos and attractors near the limit
      - 2 GB read-ahead 27 s -> 368 s; gispos 256 MB 52 s -> 61 s
      - A new holding right at the limit pushes out the temporal caches.
    * - Bypass: a full cache does not store a frame of a loop too long to fit (keep what is held: the textbook
        remedy for a cycle over capacity)
      - a simple agent's naive ideas; the user's "randomness" idea
      - 5300 MB 17.6 s -> 15.9 s, but gispos 256 MB 50 s -> 55 s
      - The ghost knows the distance of the last cycle, not the short reuse coming next: the temporal
        neighbours miss too.
    * - Round-robin choice of the cache to shrink
      - the user
      - within noise
      - LRU-first order with the pressure floor already spreads the cuts.
    * - Growth budget minus the working sets of the other caches
      - night run, 2026-12-08
      - 2 GB read-ahead 22 s -> 85 s; gispos 8000 MB 3.8 ms -> 3.5 ms
      - The frames in flight show up as working set and starve the budget.
    * - Slots above the 64-frame window are not kept by the shrink floor: a loop left behind gives its slots and its
        reservation back
      - 2026-12-22
      - A longer loop elsewhere: child calls per round 3000 -> 1500, the same speed. Peak of a loop whose end moves
        out 513 -> 960 MB (limit 1024 MB), a loop after another one 402 -> 730 MB. Bookmarks after a long play: one
        more slow round.
      - The slots are given back, their buffers are not: they stay allocated until memory pressure, and frames of
        another size cannot use them. Would need the buffers freed at the shrink first.

Design rules learned
--------------------

- **SetMemoryMax is soft.** Memory goes over it only by what the frames in flight and the working sets need,
  never by growth that buys nothing.
- **One threshold for opposite actions.** Separate marks for growing and shrinking make a contested band, where
  a loop is grown and cut forever.
- **Decide from quantities the decision does not change:** the cycle length against the limit, not the current
  headroom. Near the limit the system is bistable, and rules that feed back fall into the thrashing attractor.
- **Near the limit, only a working set that can be completed may hold memory.** A partial loop or a speculative
  slot takes memory from the temporal caches, and their neighbours are computed again.
- **Never tune a constant so that one case fits.** Argue each number from a case-free reason, then test with the
  cliff placed exactly on the loop (``scripts/mem8k_5300.avs``, ``mem8k_5500.avs``).
- **Distrust a fast old result near the limit.** Check whether it was fast only by ignoring the limit (the exempt
  ``FrontCache`` made "the old build is fine at 2 GB" meaningless).
- **Measure needs that the pressure cannot distort.** Use the stack distance, not "evictions since": a shrink is
  not reuse.

Known residual and open ideas
-----------------------------

- **The cost of a frame is not known.** A replayed range whose small source frames fit the half is cached there, up to
  half of the limit, although each hit saves only the cheapest step (3.7.5: not cached, a tenth of the memory, about
  the same speed). Timing the child call and growing only where it pays was considered and not tried: the cost
  belongs to the frame, not to the clip. In a ScriptClip that switches branches (a filter chain for 5 s out of every
  60 s, doom9 p=2053179) the frames before the switch say nothing about the ones after it, and a cache judged cheap
  by them would not hold the expensive part. Such a mistake costs speed without a bound; the memory is bounded by
  the half.
- **A loop that needs more than half of the limit is not cached,** also where it would fit (600 frames of 1080p YV24 at
  4 GB).
- **Freed frames stay in the process** until memory pressure: the host's memory shows the peak.
- **gispos at SetMemoryMax(8000):** 3.8-3.95 ms per frame at 8.0 GB, against 2.95 ms at 6.6 GB with the 85%
  mark (and 12 ms on the old build). The RGB32 display cache (800 x 8.3 MB) and the 1080p cache (800 x 3.1 MB)
  each fit the limit, but not together, and one slot per frame changes hands. There are no recomputes, only
  allocation churn. The budget is per cache; the missing piece is a shared budget that does not count frames in
  flight.
- **Choose the cache to shrink by the work saved per byte,** not by recency. That needs a per-cache cost measure,
  and timing every cache costs overhead.
- **Host hints.** The GUI knows the loop range and a player its read-ahead; a hint API would replace the
  guessing.
- **Cache at one level only.** A hit at a late step makes the earlier copies of the same frame wasted memory.
  Growth suppression does this only for the request that makes a cache grow.

Testing
-------

``helper/cache_harness``:

- ``build.bat`` builds the experiment DLL (``AVS_CACHE_EXPERIMENT``: statistics, the ``AVS_CACHE_MARK`` switch).
- ``cachebench`` replays the request patterns: ``linear``, ``bookmarks``, ``playback``, ``mpp:*``, and with
  ``--avspmod`` or ``--lookahead 28``.

Before a change to the cache or memory code goes in, run:

- ``matrix/run_matrix.ps1``: 36 cases, with and without Prefetch;
- ``run_regress_front.ps1``: 18 cases;
- ``run_gispos.sh``: the 800-frame loop at the default limit, 1024 MB and 8000 MB;
- the 8K limit cases ``mem8k_{2g,4g,5300,5500,6g}``, with read-ahead and AvsPmod access.
