# Feasibility notes: header-only `avisynth.h` shim over the C interface

Status: planning only, no code yet.

## Goal

A header-only replacement for `avisynth.h` that offers the same C++ smart-pointer
style (`PClip`, `PVideoFrame`, `AVSValue`, `GenericVideoFilter`, `IScriptEnvironment*`),
but talks to the core only through `avisynth_c.h` (see `C_API.rst`).
This removes the dependency on the compiler-specific C++ ABI (MSVC vs. GCC vtables,
name mangling, `AVS_Linkage` member-function-pointer table).
Minimal source differences are acceptable (e.g. a different init function).
Existing filters such as `c:\Github\Average` should mostly compile unchanged.

## Scope

- **In scope:** every member of the current `IScriptEnvironment` (interface version
  up to V12, including frame properties / `AVSMap`, `NewVideoFrameP`, `Invoke2/3`,
  `GetVar*`, `MakePropertyWritable`, global lock, `GetCPUFlagsEx`, ...), and all other
  public classes: `VideoInfo`, `VideoFrame`, `PVideoFrame`, `VideoFrameBuffer`,
  `IClip`, `PClip`, `GenericVideoFilter`, `AVSValue`, `PFunction`.
- **Out of scope:** `IScriptEnvironment2`, `INeoEnv` / `PNeoEnv`, `IJobCompletion`,
  `Device` / `PDevice` (CUDA). They have no C counterpart.

## Rationale (why a header-only shim)

- **ABI independence:** the plugin talks to the core only through the C ABI, so a
  MinGW/GCC, Clang or ARM64 plugin works with an MSVC-built core: no vtable layout,
  name mangling or `AVS_Linkage` member-pointer dependence.
- **C++ ergonomics kept:** `PClip`, `PVideoFrame`, `AVSValue`, `GenericVideoFilter`,
  `IScriptEnvironment*` as in `avisynth.h`.
- **No extra runtime files:** all wrapper code is compiled into the plugin. The overhead
  is small, not zero: loader table calls are indirect, user `IClip`s go through
  `avs_new_c_filter` trampolines, a core-provided child clip is wrapped by a thin proxy.
- **Exceptions stay inside the plugin:** `ThrowError` is caught in the thunks and
  converted to an error value or `fi->error`, so C++ exceptions never cross the C
  boundary.
- **Boundary layout:** the plugin exports only C entry points
  (`avisynth_c_plugin_init`, `avisynth_c_plugin_init2`); user filters are heap-allocated
  and owned by the core via `free_filter`; only smart pointers / `AVSValue` are small
  RAII objects.

## Verdict

Theoretically possible. The C API covers frame allocation, frame access, clip
creation via `avs_new_c_filter`, function registration, variables, and invoking
functions. The shim is an adapter layer.

## Mapping

| C++ concept | Shim implementation over C API |
|---|---|
| `PVideoFrame`, `VideoFrame` | Smart pointer holding `AVS_VideoFrame*` (`avs_copy_video_frame`, `avs_release_video_frame`). `VideoFrame` is an opaque, never-instantiated type; the pointer is reinterpret-cast and the methods forward to `avs_get_read_ptr_p`, `avs_get_write_ptr_p`, `avs_get_pitch_p`, `avs_get_row_size_p`, `avs_get_height_p`, etc. |
| `VideoInfo` | `AVS_VideoInfo` has the same layout; reimplement the inline helper methods. |
| `AVSValue` | C++ wrapper around `AVS_Value`; refcounting for clip/array via `avs_copy_value` / `avs_release_value`. Same constructors and `AsInt`, `AsClip`, `Defined`, `ArraySize`, `[]`, ... |
| `IClip` (user-derived) | Wrapped with `avs_new_c_filter`. `AVS_FilterInfo` callbacks (`get_frame`, `get_audio`, `set_cache_hints`, `free_filter`) dispatch to the virtuals; `user_data` points at the `IClip` object. |
| `PClip` received from core | Proxy `IClip` holding `AVS_Clip*`; `GetFrame` calls `avs_get_frame`, `GetVideoInfo` calls `avs_get_video_info`, etc. |
| `GenericVideoFilter` | Same class; `child` is the proxy. When converting to `AVS_Clip`, the underlying `AVS_Clip*` of the child is passed to `avs_new_c_filter` (`store_child`). If a proxy is returned unmodified, return the original `AVS_Clip` directly. |
| `IScriptEnvironment` | Non-virtual class wrapping `AVS_ScriptEnvironment*`: `NewVideoFrame(P)`, `MakeWritable`, `BitBlt`, `Invoke`, `SaveString`, `Sprintf`, `GetVar`/`SetVar`, `GetCPUFlags`, `CheckVersion`, ... |
| `AddFunction` | Thunk registered with `avs_add_function`; user data holds `{create_fn, original user_data}`. The thunk wraps args/env, calls `Create`, converts the returned `AVSValue`. |
| Registration | Shim exports `avisynth_c_plugin_init`, which builds the env wrapper and calls a user-provided `plugin_init2(IScriptEnvironment*)` (replaces `AvisynthPluginInit3` / `AVS_linkage`). |

## `IScriptEnvironment` coverage (inventory against `avisynth_c.h`)

Directly mapped:

| C++ member(s) | C function(s) |
|---|---|
| `GetCPUFlags`, `GetCPUFlagsEx` | `avs_get_cpu_flags`, `avs_get_cpu_flags_ex` |
| `SaveString`, `Sprintf`, `VSprintf` | `avs_save_string`, `avs_sprintf`, `avs_vsprintf` (shim can `vsnprintf` itself and call `avs_save_string`) |
| `AddFunction`, `FunctionExists` | `avs_add_function` / `avs_add_function_r`, `avs_function_exists` |
| `Invoke`, `InvokeTry`, `Invoke2(Try)`, `Invoke3(Try)` | `avs_invoke`, `avs_invoke_try`, `avs_invoke2(_try)`, `avs_invoke3(_try)`; `NotFound` is thrown by the shim when the `_try` form fails |
| `GetVar`, `GetVarDef`, `GetVarTry`, `GetVarBool/Int/Double/String/Long` | `avs_get_var`, `avs_get_var_try`, `avs_get_var_bool/int/double/string/long` |
| `SetVar`, `SetGlobalVar` | `avs_set_var`, `avs_set_global_var` |
| `NewVideoFrame`, `NewVideoFrameP` | `avs_new_video_frame_a`, `avs_new_video_frame_p(_a)` |
| `MakeWritable`, `MakePropertyWritable` | `avs_make_writable`, `avs_make_property_writable` |
| `BitBlt`, `AtExit`, `CheckVersion` | `avs_bit_blt`, `avs_at_exit`, `avs_check_version` |
| `Subframe`, `SubframePlanar`, `SubframePlanarA` | `avs_subframe`, `avs_subframe_planar`, `avs_subframe_planar_a` |
| `SetMemoryMax`, `SetWorkingDir` | `avs_set_memory_max`, `avs_set_working_dir` |
| `DeleteScriptEnvironment` | `avs_delete_script_environment` (I missed this earlier; it exists. Not for plugins to call, host-side only) |
| `ApplyMessage` | `avs_apply_message` (see `ApplyMessageEx` below) |
| `GetEnvProperty`, `Allocate`, `Free` | `avs_get_env_property`, `avs_pool_allocate`, `avs_pool_free` |
| `AcquireGlobalLock`, `ReleaseGlobalLock` | `avs_acquire_global_lock`, `avs_release_global_lock` |
| `copyFrameProps`, `getFramePropsRO/RW` | `avs_copy_frame_props`, `avs_get_frame_props_ro/rw` |
| `propNumKeys`, `propGetKey`, `propNumElements`, `propGetType` | `avs_prop_num_keys`, `avs_prop_get_key`, `avs_prop_num_elements`, `avs_prop_get_type` |
| `propGetInt/Float/Data/DataSize/Clip/Frame`, `...Saturated`, `...DataTypeHint`, `...IntArray/FloatArray` | matching `avs_prop_get_*` |
| `propSetInt/Float/Data/DataH/Clip/Frame`, `...IntArray/FloatArray`, `propDeleteKey` | matching `avs_prop_set_*`, `avs_prop_delete_key` |
| `createMap`, `freeMap`, `clearMap` | `avs_create_map`, `avs_free_map`, `avs_clear_map` |

Members **without** a C function (need a default / emulation, see next section):

| C++ member | Proposed shim behaviour |
|---|---|
| `PushContext`, `PopContext`, `ManageCache`, `PlanarChromaAlignment` | Omitted: core-internal, not for plugins (compile error on use). |
| `GetAVSLinkage` | Omitted: only served the old `AVS_linkage` registration, which is replaced by `plugin_init2`; plugin code using it must change. |
| `ApplyMessageEx(..., utf8)` | Pass-through to `avs_apply_message` (UTF-8 expected); see the gap policy. |
| `ThrowError` | Shim-defined exception, translated at the C boundary (see risks). |

Layout/core-only parts of `VideoFrame` / `VideoFrameBuffer`: **dropped**.
`VideoFrameBuffer` (all of it), `VideoFrame::GetFrameBuffer`, `GetOffset`, the
`Subframe` members (header already says: use `env->Subframe`) and the constructors /
private fields are core internals ("generally you shouldn't use these"). The shim's
`VideoFrame` is an opaque type, a reinterpret-cast `AVS_VideoFrame*`, and no layout is
exposed. A forward declaration of `VideoFrameBuffer` is enough for source compatibility
(`GetFrameBuffer` is simply not provided: minimal documented difference).

Public `VideoFrame` members kept (all have C functions): `GetPitch`, `GetRowSize`,
`GetHeight`, `GetReadPtr`, `GetWritePtr`, `IsWritable`, `IsPropertyWritable`,
`GetPixelType`, `AmendPixelType`, and the property accessors
`getProperties` / `getConstProperties` (`avs_get_frame_props_rw/ro`).
- These property accessors need an `AVS_ScriptEnvironment*` that the C frame functions
  do not take, so the shim keeps the env pointer captured at plugin init (static,
  header-only inline variable) or in the frame wrapper.
- `setProperties(const AVSMap&)`: emulate (clear + copy keys through the `avs_prop_*`
  calls), or via `avs_copy_frame_props` when the source is a frame's map. Decide.
- `GetDevice` / `PDevice` (CUDA): out of scope; `CheckMemory` returns -1
  ("disabled or non CPU frame").

## `avisynth_c.h` stays unchanged; use the loader

Decision: `avisynth_c.h` is **not modified** (struct-opaque deprecation is solved
separately, slowly). The shim simply never touches `AVS_VideoFrame` / `AVS_VideoFrameBuffer`
members; it passes `AVS_VideoFrame*` as a handle.

The linking model is `avisynth_c_loader.h` (resolves the former linking question):
- Included instead of `avisynth_c.h` (defines `AVSC_NO_DECLSPEC`); `avs_load_library(NULL)`
  gets the already loaded AviSynth instance in a plugin; every function missing from an
  older core is a **NULL entry** in `AVS_Library`. Fields `has_at_least_v9`,
  `has_at_least_v14`, `has_64bit_values`, `interface_version` / `interface_bugfix` give the
  version steps.
- The `AVSC_INLINE` helpers that call into the API (`avs_new_video_frame`, `avs_get_pitch`,
  ...) do not exist in this mode: the shim calls through `lib->avs_xxx`.
- Plugin entry points: the shim exports `avisynth_c_plugin_init` and
  `avisynth_c_plugin_init2` (V11+: double/long `AVSValue`s arrive intact; below V11 the core
  converts them to float / int32). Win32 needs the `.def` alias for the decorated name.
  Both forward to the user's `plugin_init2(IScriptEnvironment*)`.
- Win32 AviSynth+ 3.6.x-3.7.1 has NULL V8 frame-property entries (decorated exports
  only), so those fall into the emulation/default path below.
- Some functions exist before they work reliably (see "API functions fixed later than
  they appeared" in `avisynth_c.h` and the per-function versions in the loader): the
  shim's "available" test must use the version where it is *usable*, not just a non-NULL
  pointer.

### Emulating missing entry points

Same idea as the `AVS_LinkIsMissing` defaults, but per method: if the `lib->` entry is
NULL, the shim computes the result itself. Examples:
- `VideoInfo::IsYA()`, `Is440()`, `Is410()`, `Is411()`, `IsChannelMaskKnown`,
  `NumComponents`, `BitsPerComponent`, ...: derived from `pixel_type` bit tests (the
  `AVS_VideoInfo` layout is public and stable) when `avs_is_ya` etc. are NULL.
- `GetVarBool/Int/Double/String/Long`, `GetVarTry`: via `avs_get_var` plus type tests.
- `Invoke2/Invoke3`: fall back to `avs_invoke` (implicit `last` prepended to the args).
- `NewVideoFrameP`: `avs_new_video_frame_a` + `avs_copy_frame_props` if present,
  otherwise plain new frame.
- Frame properties on a core without them: return "error / not found" values
  (`*error` set), `getFramePropsRO` returns an empty map, the writes return failure.

## Policy for remaining C API gaps

The C API is somewhat behind the C++ interface, and the C API is **not going to be
extended** just for the shim. Members without a C counterpart follow one of three rules,
documented in the shim header per member:
1. **Pass-through:** forward to the nearest C function ignoring the extra parameter,
   e.g. `ApplyMessageEx(frame, vi, msg, size, tc, hc, bc, utf8)` calls `avs_apply_message`
   (which takes UTF-8; the `utf8` flag is ignored, so non-UTF-8 ANSI text on Windows is
   passed unconverted; an optional ANSI-to-UTF-8 conversion remains a cheap improvement).
2. **No-op / neutral default:** none left.
3. **Omitted** (compile error on use): core-internal members `PushContext`,
   `PopContext`, `ManageCache`, `PlanarChromaAlignment`, `GetAVSLinkage`,
   `VideoFrame::CheckMemory` (debug-core-only 0xDEADBEEF overrun guard check), plus
   `VideoFrameBuffer`, `GetFrameBuffer`, `GetOffset`, `Device`.

## Missing API calls: defaults, like `AVS_Linkage`

`avisynth.h` already handles calls missing from an older/other core through the
`AVS_LinkIsMissing` / `AVS_LinkCall*` / `AVS_LinkCallOptDefault` macros
(`avisynth.h` ~line 526-551): if `AVS_linkage` is null, or the entry lies beyond
`AVS_linkage->Size`, or the pointer is null, a default (0 / `*this` / void) is used.

The shim can use the same idea: where a C API function is unavailable (older core,
`avs_check_version` / interface-version query, or a null entry in the dispatch
table) the wrapper method falls back to a default or to a reduced implementation
rather than failing to link or crashing. Candidates: frame properties / `AVSMap`,
`NewVideoFrameP`, `GetNeoEnv`-style extras, newer cache hints.

## Risks / open questions

1. **Exceptions across the C boundary.** `ThrowError` cannot propagate through C.
   - Create/apply thunk: catch the shim exception, return `avs_new_value_error`
     (or set the result via `avs_add_function_r`).
   - `get_frame` / `get_audio` / `get_parity` thunks: `AVS_FilterInfo::error` exists
     ("should be set whenever there is an error to report", cleared before each
     callback). The thunk catches the shim exception, stores the message (kept alive
     in the filter object) in `fi->error` and returns null/0. Verify in the core that
     this is honoured for every callback, including from MT prefetch threads.
   - Calls the plugin makes *into* the core (e.g. `child->GetFrame`) report errors
     through `avs_clip_get_error` / `avs_get_error`; the proxy `IClip` must check them
     after each call and rethrow as the shim exception.
2. **Linking.** Decided: `avisynth_c_loader.h` (see above). Remaining detail: the
   shim's `AVS_Library*` must be reachable from every inline wrapper method
   (header-only inline variable, set during init).
3. **Class members without a C equivalent:** see the inventory above. Also verify
   `PFunction` / function-typed `AVSValue` (C: `avs_val_is_function`, `avs_invoke3`,
   v14), the 64-bit `AVSValue` types (`'l'`, `'d'` need `avs_release_value` per the C
   header comments), and `AVSValue` array deep-copy semantics. MT mode is reported
   through `set_cache_hints` (`CACHE_GET_MTMODE`), same semantics as C++.
   Because the shim must run on cores of different interface versions, each newer
   `avs_*` function (V8 props, V9, V11, V12, V14) needs the null-entry default scheme.
4. **Lifetime.** `free_filter` must delete the user `IClip`; the child proxy must
   release its `AVS_Clip` exactly once. Avoid refcount cycles.
5. **Inline varargs** (`ThrowError`, `Sprintf`): format with `vsnprintf` in the shim,
   then throw / `avs_save_string`.
6. **Header coexistence:** the shim must not be included together with the real
   `avisynth.h` (same type names); guard against it.

## Expected source differences for a plugin like `Average`

- Replace `AvisynthPluginInit3(env, AVS_linkage)` by `plugin_init2(env)`
  (no `AVS_linkage` global).
- `AddFunction`, `Create` signature `AVSValue (AVSValue args, void* user_data, IScriptEnvironment* env)`,
  `GenericVideoFilter`, `PVideoFrame`, `GetFrame` unchanged.

## Next steps (when planning is finished)

1. Pick the linking model (import lib vs. table) and the error-propagation mechanism.
2. Inventory used `IScriptEnvironment` / `VideoFrame` / `AVSValue` members and map each
   to a C API call with a fallback default.
3. Prototype the shim and port `Average` as the first test.
