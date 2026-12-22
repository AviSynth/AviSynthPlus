#ifndef AVS_LRUCACHE_H
#define AVS_LRUCACHE_H

#include <mutex>
#include <condition_variable>
#include <memory>
#include <cassert>
#include <list>
#include <unordered_map>
#include <algorithm>
#include <limits>
#include <cstdint>
#include <atomic>
#include "ObjectPool.h"
#include "SimpleLruCache.h"
#include "InternalEnvironment.h"

enum LruLookupResult
{
  LRU_LOOKUP_NOT_FOUND,          // Item has not been found, storage is reserved to be used by caller
  LRU_LOOKUP_FOUND_AND_READY,    // Item has been found and returned
  LRU_LOOKUP_FOUND_BUT_NOTAVAIL, // Item has been found, but is waiting for completion and is not yet ready
  LRU_LOOKUP_NO_CACHE            // Item will not be cached, no storage is returned
};

// ---------------------------------------------------------------------------------------------
// LruCache: the frame cache behind every AvsCache, plus the fixed size caches of the Prefetcher
// and the device transfer filters (CACHE_NO_RESIZE).
//
// A cache starts with capacity 0 and finds its own size from the requests it sees. Nobody tells
// it how many frames a temporal filter or a GUI will need again.
//
// Ghosts
//   Keys evicted from the cache are remembered (key only, no frame) in a ghost list, with a
//   counter 'ghosted' = how many times the key was evicted. A miss on a key that is still among
//   the ghosts means: one more slot would have turned this miss into a hit.
//   The ghost list is an LRU list with a hash index, capacity max(1024, 4 * capacity), so that a
//   cycle of a few hundred frames (AvsPmod bookmarks, a temporal filter with a large radius on a
//   few outputs) is still remembered while lookups stay O(1).
//
// Growth: limited by proven benefit
//   - A ghost hit on a key evicted at least once (ghosted >= 1) adds one slot, but at most
//     UNPROVEN_GROWTH slots in a row may be added this way ('unproven' counts them).
//   - A ghost hit on a key evicted at least twice (ghosted >= 2) proves steady reuse if the cache is
//     catching up with it, or is close to it. The 'gap' is the capacity the key lacked this time
//     (needed - capacity).
//     - catching up: the gap is not larger than at the key's previous ghost hit (tolerance 1/8, at
//       least SOFT_LIMIT_SLOTS). Bookmark cycles, a fixed range played in a loop, random access in a
//       range: the gap shrinks as the cache grows, however long the cycle is. (Not the distance
//       itself: a ghost hit always comes back from beyond the capacity, so in a growing cache its
//       distance grows too.)
//     - close: the gap is at most twice the capacity, the cycle fits in three times the cache. Needs
//       no previous ghost hit, so a short cycle is proven at its first repeat.
//     A proof resets 'unproven', so growth can go on until the whole cycle fits. A range played again
//     from the same start, each time further (play to 10 s, seek to the start, play to 15 s, ...,
//     doom9 p=2053614), first outruns the cache: the gap grows and stays far above the capacity, no
//     proof. Before, any second ghost hit was a proof. A few rounds later a cache with small frames
//     catches up with it all the same (its unproven growth is faster than the range grows); what
//     stops it there is the half limit below.
//   - A hit in a slot that unproven growth added proves that slot (and the ones before it): keys
//     that come back once, but always at the same short distance, are served from it. Example:
//     two filters reading the same source a few frames apart, like TDecimate's read-ahead and a
//     ChangeFPS in another ScriptClip branch (doom9 p=2053022, broken since 3.7.6).
//   - Patterns whose keys come back once, at an ever growing distance, never prove anything and stop
//     after UNPROVEN_GROWTH slots: stepping back after playing forward (#379), Bob/Merge mixes
//     (#270): their added slots are never hit. Before, a per-key threshold had to choose between
//     these and the bookmark case (ghosted > 0: unbounded growth in #270/#379; ghosted > 1 (3.7.6):
//     bookmarks never cached, keys reused once at a constant distance never cached either).
//   - Only a cycle that can fit is chased: in an LRU cache a cycle longer than the capacity hits nothing, and
//     the slots added only push the other caches out. A ghost hit tells the capacity the key would have
//     needed, its LRU stack distance: the capacity when it was evicted plus the misses since (each one a
//     newer key). Evictions by a shrink do not count, so memory pressure cannot make a cycle look longer.
//     - up to WINDOW_SLOTS: a working window, frames needed at about the same time (temporal radius, a
//       player's read-ahead: 28 frames in MPC-HC, Prefetch: 2 * threads). The cache may grow as far as the
//       whole limit holds frames of its size (LruBudget::slots), and always by a few slots
//       (SOFT_LIMIT_SLOTS), so SetMemoryMax stays a soft limit: with 8K frames the window alone can be more.
//     - longer: a play loop, bookmarks, scrubbing. The cache reserves the memory of the whole cycle
//       (Device::long_cycles); all reservations together may take 1/LONG_CYCLE_SHARE of the limit. A cycle
//       that does not fit beside the others is not started.
//     Why half: the cache with the smallest frames can afford the longest cycle, and that is usually the one
//     nearest the source, whose frames are the cheapest to make again (play to 10, 15, ..., 40 s, each time
//     from the start, doom9 p=2053630: 3.5 GB of the 4 GB limit for a 720p ColorBarsHD+Subtitle below six
//     resizes, the same speed). Why together: two branches, each with a cache that could afford the cycle,
//     must not take a half each. Why a reservation: with a check of the memory in use, slot by slot, both
//     stop half-way and hit nothing; and the memory in use has the frames in flight and the free buffers in
//     it, once over the half no loop would be cached any more.
//
// Shrink
//   Over a window of max(SHRINK_WINDOW_MIN, 4 * capacity) misses the deepest hit position is
//   recorded. If every hit came from the front (deepest + SHRINK_SLACK < capacity), up to a quarter
//   of the slots is given back. The window counts misses, not lookups: only new keys age the cache,
//   hits in the front (a player re-reading its read-ahead) do not.
//   A window without any hit shrinks below the slack, down to 0. A frame requested once more early
//   on (a filter reading frame 0's properties in its constructor, e.g. _ChromaLocation) makes a cache
//   grow to 1 slot; never hit again, that slot only holds a second reference to every frame, and the
//   next in-place filter (MakeWritable: Subtitle, Levels..) has to copy the whole frame.
//   A shrink never goes below the deepest slot that has ever served a hit (proven_depth). Deep slots
//   needed only now and then, e.g. by a script alternating between two branches, stay while the other
//   branch runs alone (doom9 p=2053022: every 5 s; p=2053179: clip2 for 5 s after clip1 for 60 s), so
//   the first frames after a switch need no regrowth, slot by slot, each slot costing a recalculation
//   (a backward seek for a source filter). Slots that were only added and never hit (#270, #379, the
//   frame-0 slot above) still go.
//   Evicted frames go back to the frame registry and are reused by the next NewVideoFrame; their
//   memory is only freed under memory pressure (ScriptEnvironment::ShrinkCache).
//
// Growth suppression for the caches below
//   When a cache grows for a ghost hit, it will keep that frame itself, so the caches below it in
//   the same GetFrame chain (same thread, env->GetSupressCaching(), restored by CacheStack) must not
//   grow for this request too; else one missing frame at the top makes the whole chain grow.
//   - CACHE_FAST_START (default): the caches below still store the frame at their current capacity
//     (a temporal filter below keeps its neighbour frames), they only do not grow.
//   - CACHE_OPTIMAL_SIZE (SetCacheMode): the caches below do not store it at all (Nekopanda's
//     original meaning, less memory, more recalculation).
//
// Memory limit
//   Independently of the above, ScriptEnvironment lowers the maximum capacity of the least recently
//   used caches when frame allocation hits SetMemoryMax, until the request is covered, but not below
//   working_depth() (the slots that served hits in the current and previous shrink window), and
//   raises it again by one per request (MC_NodAndExpandCache) when a cache's requested capacity is
//   above its allowed one.
// ---------------------------------------------------------------------------------------------
// The memory limit as frames of one cache's size, for the growth decision. It is read only when a growth is
// decided (a ghost hit), not on every request: the limit sits next to the device's memory counter, which
// every allocation writes, and reading it on every request of every cache made Prefetch threads wait for
// that cache line (QTGMC, 320x200, Prefetch(100): 3-4% slower).
struct LruBudget
{
  const uint64_t* limit_bytes;        // Device::memory_max
  std::atomic<uint64_t>* long_cycles; // Device::long_cycles
  double mark;                        // share of the limit (AvsCache::PressureMark)
  size_t frame_bytes;                 // 0: not known yet

  uint64_t bytes() const
  {
    return (uint64_t)((double)*limit_bytes * mark);
  }

  size_t slots() const
  {
    return (size_t)(bytes() / frame_bytes);
  }
};

template<typename K, typename V>
class LruCache : public std::enable_shared_from_this<LruCache<K, V> >
{
private:
  enum LruEntryState
  {
    LRU_ENTRY_EMPTY,
    LRU_ENTRY_AVAILABLE,
    LRU_ENTRY_ROLLED_BACK
  };

  struct LruGhostEntry
  {
    K key;
    size_t ghosted;
    size_t evicted_at;     // miss_seq when the key was evicted last
    size_t cap_at_evict;   // capacity then
    size_t last_gap;       // needed - capacity at its previous ghost hit + 1 (0: none yet)

    LruGhostEntry() :
      key(0), ghosted(0), evicted_at(0), cap_at_evict(0), last_gap(0)
    {
    }

    LruGhostEntry(K key, size_t ghosted, size_t evicted_at = 0, size_t cap_at_evict = 0, size_t last_gap = 0) :
      key(key), ghosted(ghosted), evicted_at(evicted_at), cap_at_evict(cap_at_evict), last_gap(last_gap)
    {
    }
  };

  struct LruEntry
  {
    K key;
    V value;
    size_t locks;      // the number of threads waiting on this entry. used to prevent eviction when readers are waiting on it
    size_t ghosted;    // the number of times this entry has entered the ghost list
    size_t last_gap;   // LruGhostEntry::last_gap, kept while the key is in the cache
    std::condition_variable ready_cond;
    enum LruEntryState state;

    LruEntry(const K& key)
    {
      reset(key, V());
    }

    void reset(const K& k, const V& v)
    {
      key = k;
      value = v;
      locks = 0;
      ghosted = 0;
      last_gap = 0;
      state = LRU_ENTRY_EMPTY;
    }

  private:
    LruEntry(const LruEntry&);
    LruEntry& operator=(const LruEntry&);
  };

  typedef LruEntry entry_type;
  typedef entry_type* entry_ptr;
  typedef SimpleLruCache<K, entry_ptr> CacheType;

  typedef size_t  size_type;

  static constexpr size_t GHOST_MIN_CAPACITY = 1024;
  static constexpr size_t UNPROVEN_GROWTH = 32;
  static constexpr size_t SHRINK_WINDOW_MIN = 64;
  static constexpr size_t SHRINK_SLACK = 8;
  static constexpr size_t SOFT_LIMIT_SLOTS = 16;
  static constexpr size_t WINDOW_SLOTS = 64;     // cycles up to this are working windows, longer ones need a reservation
  static constexpr size_t LONG_CYCLE_SHARE = 2;  // all reservations together: 1/LONG_CYCLE_SHARE of the memory limit

  CacheMode mode;
  CacheType MainCache;
  ObjectPool<entry_type> EntryPool;
  mutable std::mutex mutex;

  // ghost list: LRU order in the list, index for O(1) lookup
  std::list<LruGhostEntry> GhostList;
  std::unordered_map<K, typename std::list<LruGhostEntry>::iterator> GhostIndex;
  size_t GhostCapacity = GHOST_MIN_CAPACITY;

  size_t unproven = 0;          // slots added since the last proof of steady reuse
  size_t window_misses = 0;     // misses in the current shrink window
  size_t window_max_depth = 0;  // deepest hit position + 1 in the current shrink window
  size_t last_window_max_depth = 0; // the same for the previous window
  size_t proven_depth = 0;      // deepest hit position + 1 ever: a shrink keeps these slots while the cache is in use
  size_t miss_seq = 0;          // misses so far (stored or not): each one a key newer than the others
  std::atomic<uint64_t>* reserve_total = nullptr; // Device::long_cycles, once this cache has reserved
  uint64_t reserved = 0;        // this cache's part of it, in bytes

#ifdef AVS_CACHE_EXPERIMENT
public:
  // helper/cache_harness statistics, updated under 'mutex', read unlocked (approximate is fine)
  size_t stat_ghost_hits = 0; // miss in main cache, found among the ghosts
  size_t stat_grows = 0;      // capacity +1 steps
  size_t stat_evictions = 0;
  size_t stat_shrinks = 0;    // shrink steps
private:
#endif

  // like SimpleLruCache::lookup: found -> moved to front; not found -> new front entry (oldest dropped)
  LruGhostEntry* GhostLookup(const K& key, bool* found)
  {
    auto it = GhostIndex.find(key);
    if (it != GhostIndex.end()) {
      *found = true;
      GhostList.splice(GhostList.begin(), GhostList, it->second);
      return &GhostList.front();
    }
    *found = false;
    while (GhostList.size() >= GhostCapacity && !GhostList.empty()) {
      GhostIndex.erase(GhostList.back().key);
      GhostList.pop_back();
    }
    GhostList.emplace_front(key, 0);
    GhostIndex[key] = GhostList.begin();
    return &GhostList.front();
  }

  // follows the main capacity, called after every resize
  void GhostFitCapacity()
  {
    GhostCapacity = std::max(GHOST_MIN_CAPACITY, MainCache.capacity() * 4);
    while (GhostList.size() > GhostCapacity) {
      GhostIndex.erase(GhostList.back().key);
      GhostList.pop_back();
    }
  }

  void Reserve(uint64_t bytes)
  {
    if (reserve_total != nullptr && bytes != reserved) {
      reserve_total->fetch_add(bytes - reserved, std::memory_order_relaxed); // less than before: wraps around, a subtraction
      reserved = bytes;
    }
  }

  // Is the growth for a cycle that needs 'needed' slots worth it? See the class comment.
  // Two caches deciding at the same moment may both pass: the limit is soft, no lock for it.
  bool Affordable(size_t needed, const LruBudget* budget)
  {
    if (needed <= SOFT_LIMIT_SLOTS || budget == nullptr || budget->frame_bytes == 0)
      return true;
    const size_t cap = MainCache.capacity();
    if (needed <= WINDOW_SLOTS)
      return needed <= std::max(budget->slots(), cap + SOFT_LIMIT_SLOTS);
    const uint64_t bytes = (uint64_t)std::max(needed, cap + 1) * budget->frame_bytes;
    const uint64_t others = budget->long_cycles->load(std::memory_order_relaxed) - reserved;
    if (others + bytes > budget->bytes() / LONG_CYCLE_SHARE)
      return false;
    reserve_total = budget->long_cycles;
    Reserve(bytes);
    return true;
  }

  // Called at the start of every non-suppressed lookup, under 'mutex'.
  // Closes the shrink window when it is full, see the class comment.
  void ShrinkTick(const LruBudget* budget)
  {
    const size_t cap = MainCache.capacity();
    if (window_misses < std::max<size_t>(SHRINK_WINDOW_MIN, cap * 4))
      return;
    if (mode != CACHE_NO_RESIZE) {
      // no hit at all in the window: the slack is not needed either, the cache may go down to 0,
      // but never below the deepest slot that ever served a hit (proven_depth), see the class comment.
      const size_t need = std::max(window_max_depth == 0 ? 0 : window_max_depth + SHRINK_SLACK, proven_depth);
      if (need < cap) {
        const size_t target = std::max(need, cap - (cap + 3) / 4);
        unproven = std::min(unproven, target);
        MainCache.resize(target);
        GhostFitCapacity();
#ifdef AVS_CACHE_EXPERIMENT
        stat_shrinks++;
#endif
      }
    }
    // the reservation follows what the cache really holds: a cycle given up does not block the others
    if (reserved != 0 && budget != nullptr) {
      const size_t held = MainCache.capacity();
      Reserve(held > WINDOW_SLOTS ? (uint64_t)held * budget->frame_bytes : 0);
    }
    window_misses = 0;
    last_window_max_depth = window_max_depth;
    window_max_depth = 0;
  }

  static bool MainEvictEvent(CacheType* cache, const typename CacheType::Entry& entry, void* userData)
  {
    if (entry.value->locks > 0)
      return false;

    LruCache* me = reinterpret_cast<LruCache*>(userData);
#ifdef AVS_CACHE_EXPERIMENT
    me->stat_evictions++;
#endif

    bool ghost_found;
    auto *g = me->GhostLookup(entry.key, &ghost_found);
    if (!ghost_found)
    {
      *g = LruGhostEntry(entry.key, entry.value->ghosted + 1, me->miss_seq, me->MainCache.capacity(), entry.value->last_gap);
    }
    else
    {
      g->ghosted++;
      g->evicted_at = me->miss_seq;
      g->cap_at_evict = me->MainCache.capacity();
    }

    entry.value->reset(0, NULL);
    me->EntryPool.Destruct(entry.value);
    return true;
  }

public:

  typedef std::pair<entry_ptr, std::shared_ptr<LruCache> > handle;

  LruCache(size_type capacity, CacheMode mode) :
    mode(mode),
    MainCache(capacity, &MainEvictEvent, reinterpret_cast<void*>(this))
  {
  }

  ~LruCache()
  {
    Reserve(0);
  }

  size_type size() const
  {
    return MainCache.size();
  }

  // slots that served hits lately (current and previous shrink window): memory pressure leaves these
  size_t working_depth() const
  {
    std::unique_lock<std::mutex> global_lock(mutex);
    return std::max(window_max_depth, last_window_max_depth);
  }

  size_t requested_capacity() const
  {
    return MainCache.requested_capacity();
  }

  size_t capacity() const
  {
    return MainCache.capacity();
  }

#ifdef AVS_CACHE_EXPERIMENT
  size_t ghost_capacity() const
  {
    return GhostCapacity;
  }
#endif

  void limits(size_t* min, size_t* max) const
  {
    std::unique_lock<std::mutex> global_lock(mutex);

    MainCache.limits(min, max);
  }

  void set_limits(size_t min, size_t max)
  {
    std::unique_lock<std::mutex> global_lock(mutex);

    MainCache.set_limits(min, max);
  }

  // budget: the memory limit and the reservations of the device (nullptr: no limit)
  LruLookupResult lookup(const K& key, handle *hndl, bool block_for_completion, V& foundItem, bool* suppressCaching = nullptr,
    const LruBudget* budget = nullptr)
  {
    // suppress: a cache above us in this GetFrame chain has just grown to keep this frame itself
    const bool suppress = (suppressCaching != nullptr) && *suppressCaching;
    hndl->first = nullptr; // clear handle

    std::unique_lock<std::mutex> global_lock(mutex);

    if (!suppress)
      ShrinkTick(budget);

    bool found;
    size_t hit_pos = 0;
    // CACHE_OPTIMAL_SIZE: a suppressed request is not stored at all
    const bool lookup_only = suppress && mode == CACHE_OPTIMAL_SIZE;
    entry_ptr* entryp = MainCache.lookup(key, &found, lookup_only, &hit_pos);
    if (!found)
      miss_seq++;

    if (found)
    {
      if (!suppress) {
        window_max_depth = std::max(window_max_depth, hit_pos + 1);
        proven_depth = std::max(proven_depth, hit_pos + 1);
        // a hit in a slot added by unproven growth proves that slot and the ones before it
        const size_t cap = MainCache.capacity();
        if (hit_pos + 1 < cap)
          unproven = std::min(unproven, cap - 1 - hit_pos);
        else
          unproven = 0;
      }
      entry_ptr entry = *entryp;

      if (!block_for_completion && (entry->state != LRU_ENTRY_AVAILABLE))
      {
        return LRU_LOOKUP_FOUND_BUT_NOTAVAIL;
      }

      // wait until data becomes available
      ++(entry->locks);
      while (entry->state == LRU_ENTRY_EMPTY)
      {
        entry->ready_cond.wait(global_lock);

        switch (entry->state)
        {
        case LRU_ENTRY_EMPTY:           // do nothing, spurious wakeup
          break;
        case LRU_ENTRY_AVAILABLE:       // finally, data available
          break;
        case LRU_ENTRY_ROLLED_BACK:     // whoever we were waiting for decided to step back. we take over his place.
          entry->state = LRU_ENTRY_EMPTY;
          *hndl = handle(entry, this->shared_from_this());
          return LRU_LOOKUP_NOT_FOUND;
        default:
          assert(0);
        }
      }
      // copy and return entry->value before releasing lock
      foundItem = entry->value;
      --(entry->locks);
      return LRU_LOOKUP_FOUND_AND_READY;
    }
    else if (suppress && entryp != NULL)
    {
      // CACHE_FAST_START, suppressed: store at the current capacity, no ghost bookkeeping, no growth
      *entryp = EntryPool.Construct(key);
      entry_ptr entry = *entryp;
      *hndl = handle(entry, this->shared_from_this());
      entry->locks = 1;
      entry->ghosted = 0;
      entry->last_gap = 0;
      entry->value = NULL;
      return LRU_LOOKUP_NOT_FOUND;
    }
    else if (suppress == false)
    {
      // ghost: self-tuning caching algorithm, see the class comment
      bool ghost_found;
      auto *g = GhostLookup(key, &ghost_found);
      assert(g != NULL);
      window_misses++;
      if (!ghost_found)
      {
        *g = LruGhostEntry(key, 0);
      }
      else if (g->ghosted >= 1)
      {
#ifdef AVS_CACHE_EXPERIMENT
        stat_ghost_hits++;
#endif
        // the capacity this key would have needed to be a hit (LRU stack distance), see the class comment
        const size_t needed = g->cap_at_evict + (miss_seq - g->evicted_at);
        // steady reuse proven: the cache is catching up with the key or is close to it, see the class comment
        const size_t cap = MainCache.capacity();
        const size_t gap = (needed > cap ? needed - cap : 0) + 1; // +1: 0 means 'no previous ghost hit'
        if (g->ghosted >= 2 &&
          ((g->last_gap != 0 && gap <= g->last_gap + std::max(SOFT_LIMIT_SLOTS, g->last_gap / 8)) || // catching up
           (cap > 0 && gap <= 2 * cap)))                                                              // close
          unproven = 0;
        g->last_gap = gap;
        if (mode != CACHE_NO_RESIZE && Affordable(needed, budget))
        {
          if (unproven < UNPROVEN_GROWTH)
          {
            MainCache.resize(MainCache.capacity() + 1);
            GhostFitCapacity();
            unproven++;
#ifdef AVS_CACHE_EXPERIMENT
            stat_grows++;
#endif
          }
          // this cache keeps the frame: the caches below must not grow for it as well
          if (suppressCaching != nullptr)
            *suppressCaching = true;
        }
      }

      if (entryp != NULL)
      {
        *entryp = EntryPool.Construct(key);
        entry_ptr entry = *entryp;
        *hndl = handle(entry, this->shared_from_this());
        entry->locks = 1;
        entry->ghosted = g->ghosted;
        entry->last_gap = g->last_gap;
        entry->value = NULL;
        return LRU_LOOKUP_NOT_FOUND;
      }
      else
      {
        g->ghosted++;
        g->evicted_at = miss_seq;
        g->cap_at_evict = MainCache.capacity();
        return LRU_LOOKUP_NO_CACHE;
      }
    } // if
    else {
      assert(entryp == nullptr);
      return LRU_LOOKUP_NO_CACHE;
    }
  }

  void commit_value(handle *hndl)
  {
    std::unique_lock<std::mutex> global_lock(mutex);

    // mark data as ready
    entry_ptr e = hndl->first;
    e->state = LRU_ENTRY_AVAILABLE;
    --(e->locks);

    // notify waiters
    global_lock.unlock();
    e->ready_cond.notify_all();

    hndl->second.reset();
  }

  void rollback(handle *hndl)
  {
    std::unique_lock<std::mutex> global_lock(mutex);

    entry_ptr e = hndl->first;
    assert(e->locks > 0);

    if (e->locks == 1)
    {
      MainCache.remove(e->key);
    }
    else
    {
      // others have started waiting for this data, so another one will have to take over
      --(e->locks);
      e->state = LRU_ENTRY_ROLLED_BACK;

      // notify one waiter
      global_lock.unlock();
      e->ready_cond.notify_one();
    }

    hndl->second.reset();
  }
};

#endif  // AVS_LRUCACHE_H
