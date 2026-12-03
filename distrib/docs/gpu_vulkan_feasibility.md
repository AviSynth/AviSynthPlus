# GPU devices in AviSynth+: CUDA state and Vulkan feasibility

Knowledge base. Started 2026-10-29. Status: **survey + gap-fit, nothing implemented yet**.

The goal is to add a **Vulkan device** next to the existing CPU and CUDA devices, show it working with an
`Invert` demo, and then port some basic AviSynth filters in an **external pack**, the way Nekopanda did for CUDA.
The main point of the interface is to **keep the filter chain on the GPU** so that frames are not copied to host
memory and back between filters.

Sources checked:

- AviSynth+ `master` @ f176fd8d (`avs_core/core/DeviceManager.*`, `avisynth.cpp`, `cache.cpp`, `avisynth.h`,
  `avisynth_c.h`, rst docs)
- `D:\github\AviSynthCUDAFilters` (pinterf fork, last commit 2021-03-03), mainly `documentation/AvisynthCUDAFilters.txt`
- AviSynth+ issue #429 (2025)
- VapourSynth posts: *Experimental GPU Support* (2026-08-19), *R80 – GPU Support For Everyone* (2026-09-16),
  *R81 – Vulkan Exportable Memory is Difficult* (2026-10-22), plus the `vukvuk2` branch files `include/VSVulkan4.h`,
  `sdk/gpu_invert_example.c` and `sdk/gpu_invert_driver_example.cpp`

---

## 1. Fact check of the starting assumptions

| Claim | Verdict | Details |
|---|---|---|
| The CUDA interface can be turned on with a CMake flag | **True** | `ENABLE_CUDA` (default OFF), `CMakeLists.txt:166`. It uses `FindCUDAToolkit` (CMake ≥ 3.19.5) or the older `FindCUDA`, links `CUDA::cudart_static`, and adds the PUBLIC define `ENABLE_CUDA` to AvsCore. CI never builds it. |
| CUDA-aware filters were built against the CUDA SDK and the Neo `IScriptEnvironment` | **True** | They use `PNeoEnv` / `INeoEnv` (`avisynth.h:1916`). The pack's own `include/avisynth.h` is at interface **V8**; the core is now at **V14**. |
| CPU and GPU (CUDA only) are enums; OnCPU/OnCUDA logic is in the rst | **True** | `AvsDeviceType { DEV_TYPE_NONE=0, DEV_TYPE_CPU=1, DEV_TYPE_CUDA=2, DEV_TYPE_ANY=0xFFFF }` is a **bit mask**, so `4` is free for Vulkan. The docs are in `syntax/syntax_internal_functions_global_options.rst` (SetMemoryMax, OnCPU, OnCUDA). |
| The filter base C++ code is old | **True, older than 2020** | The AvsCUDA copies of internal filters (Invert, Merge, resizers, ConvertBits, Focus, Turn, conditional functions) were last changed by Nekopanda on 2018-03-31. The repo starts in 2017-07 (`InvertNegCUDA`). pinterf's adaptation is from 2021-02. Since then the internal filters have changed a lot: new formats, float support everywhere, frame properties, resizer parameters, ConvertBits dithering, NEON and AVX-512 paths. **Use AvsCUDA only as a reference for kernels and the device pattern, never as a code base.** |
| Still worked in 2025 / someone was experimenting | **True** | Issue #429 (opened 2025-03-01, closed 2025-03-14) was from a plugin author adding `DEV_TYPE_CUDA` to their own plugin. The CPU→CUDA transfer copied fewer bytes than the VFB data size for some sizes. Fixed in b90c67d and listed in `changelist374.rst:155`. |
| "VapourSynth has had a GPU interface since 2020/2021" | **Not supported by the sources** | The posts present core GPU support as new in 2026: experimental in branch `vukvuk2` (2026-08-19), released in **R80 (2026-09-16)**, with exportable-memory fixes in **R81 (2026-10-22)**. Earlier VS GPU plugins (OpenCL/CUDA) each did their own upload and download, and there were no GPU frames in the core. If the 2020/2021 date refers to something else, add the source here. |
| VS internal filters run natively on Vulkan 1.4, not CUDA | **True** | Per the 2026-08-19 post, "all internal core filters have GPU support", with full parity except a few esoteric resize transfer options. `VS_VULKAN_API_VERSION = VK_API_VERSION_1_4`. CUDA plugins can work through exported memory and semaphore handles. |

---

## 2. What AviSynth+ has today (the device framework)

### 2.1 Core objects

| Item | Where | Notes |
|---|---|---|
| `Device` (internal abstract class) | `core/DeviceManager.h:16` | Has `device_type`, `device_id` (global, CPU=0) and `device_index` (per type), plus `memory_max`, `memory_used` (atomic) and `free_thresh`. Virtuals: `SetMemoryMax`, `Allocate(size, margin) → BYTE*`, `Free`, `GetName`, `AddCompleteCallback`/`GetAndClearCallbacks`, `SetActiveToCurrentThread`, `GetComputeStream → void*`, `SetDeviceOpt` and `GetAlignmentRequirement`. |
| `CPUDevice` | `DeviceManager.cpp:143` | Allocates with `new BYTE[size+64]` (64-byte SIMD overread safety). |
| `CUDACPUDevice` | `:232` | A CPU device that can optionally use **pinned host** memory (`cudaHostAlloc`, enabled with `SetDeviceOpt(DEV_CUDA_PINNED_HOST)`). It is used whenever there is at least one CUDA device. Still has a FIXME: pinned memory adds only 16 overread bytes, not 64. |
| `CUDADevice` | `:325` | Uses `cudaMalloc`/`cudaFree`. The default memory max is 768 MB, clamped to total − 128 MB. Alignment comes from the texture alignment and texture pitch alignment properties. The compute stream is **compiled out** (`ENABLE_CUDA_COMPUTE_STREAM 0`), so all kernels run on the default stream. |
| `DeviceManager` | `:469` | Has one CPU device and a `vector` of CUDA devices. `GetDevice`/`GetNumDevices` use a hard-coded `switch` over the types. A CUDA index wraps around (`index % count`). |
| `DeviceSetter` | `:568` | RAII guard for switching the thread's current device (TLS `currentDevice`). |
| `QueuePrefetcher` | `:582` | Upstream prefetch thread plus LRU cache. |
| `FrameTransferEngine` (abstract) + `CUDAFrameTransferEngine` | `:772`, `:794` | Async `cudaMemcpyAsync` on its own stream, an event per frame, and an LRU of transferred frames. It also transfers **frame-type frame properties**. `CreateTransferEngine` (`:1160`) supports only the CPU↔CUDA and CUDA↔CUDA pairs. |
| `OnDevice` filter | `:1182` | Script functions `OnCPU(c[num_prefetch]i)` and `OnCUDA(c[num_prefetch]i[device_index]i)`, plus function-object variants (`OnCPU(func)`) that run a function with a given current device. It reports `CACHE_GET_DEV_TYPE → DEV_TYPE_ANY` and `CACHE_GET_CHILD_DEV_TYPE → upstream type`. |
| `CopyCUDAFrame` | `:1328` | Copies a whole frame between any CPU/CUDA pair. |

### 2.2 Device logic spread through the core (`avisynth.cpp`)

- **Frame allocation is per device.** `GetNewFrame(size, margin, device)` → `GetFrameFromRegistry(size, device)` → `AllocateFrame` → `VFBStorage(…, device)` → `device->Allocate`. The 85 % limit check, `ShrinkCache(device)` and memory accounting are all per device. **This works for any device type without changes.**
- **Caches are per device.** `CacheGuard` keeps a `deviceCaches` list and builds one `AvsCache` per current device (`cache.cpp:630`). `AvsCache` checks that the returned frame's device matches and throws "Frame device mismatch" if not.
- **Static device check at Invoke time** (`avisynth.cpp:5866`): `CheckChildDeviceTypes` throws `Device unmatch: X[CPU] does not support [CUDA] frame`.
- `GetOnDeviceFrame(src, device)` (`:6430`) allocates a frame with the same layout on another device.
- **Hard-coded CUDA branches** (`#ifdef ENABLE_CUDA`):
  - `frame_align` and `plane_align` are raised to the CUDA pitch and texture alignment (`:2610`).
  - `MakeWritable` copies CUDA frames with `CopyCUDAFrame` (`:4630`).
  - `ApplyMessageEx` downloads the frame, draws the text and uploads it again (`:6557`).
- **Places that assume a CPU device:** the `Subframe*` alignment checks run only for CPU devices (`:4734…`); the debug overrun checks are CPU only (`:974`, `interface.cpp:652`); `Crop` skips its align-copy when the current device is not the CPU (`transform.cpp:339`).
- **Script side:** `SetMemoryMax(amount, type, index)`, `SetDeviceOpt(opt, val)` (Neo), and the globals `DEV_TYPE_CPU`, `DEV_TYPE_CUDA`, `DEV_CUDA_PINNED_HOST` and `DEV_FREE_THRESHOLD` (`:2694`). `AEP_NUM_DEVICES` is in both the C++ and C API.

### 2.3 Plugin-facing API

- C++: the `INeoEnv` "CUDA Support" block (`avisynth.h:2097`) has `GetDevice(type, index)`, `GetDevice()`, `GetDeviceType`, `GetDeviceId`, `GetDeviceIndex`, `GetDeviceStream → void*`, `DeviceAddCallback`, `NewVideoFrame(vi, PDevice[, prop_src])` and `GetFrame(clip, n, PDevice)`. `PDevice` exposes `GetType/GetId/GetIndex/GetName`, and `VideoFrame::GetDevice()` exists. Getting `PNeoEnv` goes through `AVS_linkage->GetNeoEnv`. The header comment says **"the interface is not stable"**.
- C API: has only `AVS_CACHE_GET_DEV_TYPE` (601), `AVS_CACHE_GET_CHILD_DEV_TYPE` (602), `AVS_AEP_NUM_DEVICES` and an opaque `void* device` field in the VFB struct. There are **no device functions**.
- A filter declares device support through `SetCacheHints(CACHE_GET_DEV_TYPE)`. When it does not answer (returns 0), it is treated as **CPU only**.

### 2.4 Internal filters that are device-aware today

- **Device-transparent (answer with the child's types):** `Crop` (CPU|CUDA, masked explicitly), `Splice` (`++`, `+`), `Interleave`, `AudioDub`, the `NonCachedGenericVideoFilter` family (SelectEvery, SelectRangeEvery, SeparateFields/Rows, Assume*, ComplementParity, Fieldwise), `SingleFrame`, `ConditionalSelect`, `ConditionalFilter`, `ScriptClip`, `ConditionalReader` and `UseVar`.
- **CPU source that accepts any child:** `StaticImage` (BlankClip and similar).
- **Gap:** pure frame-index remappers that derive from `GenericVideoFilter` (`Trim`, `FreezeFrame`, `DeleteFrame`, `DuplicateFrame`, `Reverse`, `Loop`) answer 0, so they count as **CPU only** and break a GPU chain. Making them device-transparent is cheap and is needed for Vulkan too. `Crop` masks `(CPU|CUDA)` explicitly and would need `| VULKAN`.

### 2.5 The external CUDA pack (`AviSynthCUDAFilters`)

- **Build:** VS2019 `.vcxproj` files with CUDA SDK 11.2. Windows only, no CMake. Submodules: KNNEDI3 (`pinterf/NNEDI3` cuda branch) and KMaskTools (`pinterf/masktools` cuda branch).
- **Modules:** **KTGMC** (CUDA QTGMC: YV12 8-bit only, TR ≤ 2, overlap = blksize/2, NNEDI3 EDI only, no denoise), **KNNEDI3**, **KFM** (Amatsukaze IVTC and deinterlace, KDeband, KEdgeLevel, KDeblock, KTemporalNR), **AvsCUDA** (CUDA versions of internal filters), **GRunT** (Neo) and **KMaskTools** (`mt_lut`, `mt_lutxy`).
- **AvsCUDA filter list:** `Align`, `Weave`, `DoubleWeave`, `Invert`, `Merge`/`MergeLuma`/`MergeChroma`, `ConvertBits`/`ConvertTo8bit`/`ConvertTo16bit`/`ConvertToFloat`, all the `*Resize` filters, `Blur`/`Sharpen`/`TemporalSoften`/`SpatialSoften`, `TurnLeft`/`TurnRight`/`Turn180`, the runtime functions (`AverageLuma…`, `*Difference…`, `*PlaneMin`/`Max`/`Median`), `CUDAComputeCapability` and `CUDADeviceName`.
- **Pattern:**
  - The plugin registers functions under the **same names as the internal filters**, so they shadow the built-ins. Each filter contains both a CPU path (duplicated SSE2/AVX/AVX2 code from 2018) and a CUDA path.
  - `SetCacheHints(CACHE_GET_DEV_TYPE) → GetDeviceTypes(child) & (CPU|CUDA)`.
  - `GetFrame` does `PNeoEnv env = env_;`, branches on `env->GetDeviceType()`, launches `<<<blocks, threads>>>` on the default stream and uses `DEBUG_SYNC`.
  - Per-device constant tables use `DeviceLocalData<T>`.
- **Lessons for Vulkan:**
  1. Shadowing internal filters with full copies makes them diverge from the core. The Vulkan pack should register **distinct names** (or a prefix), or provide **only the GPU path** and refuse CPU frames.
  2. Restrictions on parameters and formats are acceptable for the first version if they fail with a clear error.
  3. The common "glue" filters must be available on the GPU, or a chain cannot stay on the GPU.
- Usage pattern: `src.OnCPU(2).KTGMC(...).OnCUDA(2)`, with `SetMemoryMax(2048, type=DEV_TYPE_CUDA)`.

---

## 3. What VapourSynth did (R80/R81, Vulkan 1.4)

| Topic | VapourSynth design |
|---|---|
| API floor | **Vulkan 1.4**, required rather than negotiated. Chosen as "the only single API solution" for Windows, Linux and macOS (macOS through MoltenVK). OpenCL was rejected as a dead end. |
| Device | The **core** creates the instance and `VkDevice`, and plugins share it. Only **one GPU** at a time. The default pick is discrete first, then most VRAM. Script calls: `core.vulkan_devices()`, `core.set_vulkan_device(i)` (before first use). Plugins that need extra features (e.g. FFmpeg Vulkan decode in BestSource) can create their own `VkDevice` and share memory with the core. |
| Frames | New GPU node and GPU frame types. **One `VkBuffer` per plane** with the same stride and padding layout as a CPU frame. Planes are reference-counted individually and pass through. **No copy-on-write**: a filter must copy to a new frame before writing. FFmpeg uses `VkImage`; VS deliberately uses buffers. |
| Transfer | `std.GPUUpload()` and `std.GPUDownload()`. They are **inserted implicitly with a warning** when needed, and `set_output()` on a GPU node adds a download. Multi-input filters need all inputs on the same side, and variable format or size is not allowed on the GPU. |
| Memory | `max_vram_cache_size()` defaults to about 2/3 of VRAM on discrete GPUs, with conservative limits on iGPUs. There is **no swap**: running out of VRAM crashes, after a few retries. |
| Sync | **Timeline semaphores.** Each plane carries a `(readySemaphore, readyValue)` producer pair. |
| Plugin API | `VSVulkan4.h` → `VSVULKANAPI` via `getVulkanAPI`. Main parts: device info and selection; core handles and a dispatch table (`VK_NO_PROTOTYPES`); `newGPUVideoFrame`, `getGPUPlane`, `setGPUPlaneProducer`; timelines; pooled scratch buffers and memory; **VRAM reservations** for external allocations; **exec pools** (`createGPUExecPool(vqCompute/vqTransfer)`, `gpuExecAcquire`, `gpuExecReadsFrame` (adds waits and **keeps the frames alive until completion**), `gpuExecWritesPlane`, `gpuExecSubmit`); `exportGPUPlane`/`exportGPUSemaphore` for CUDA interop; and `waitGPUFrame`. The filter flag `ffGPUOutput` and the arg type `vnode:gpu` mark GPU filters. |
| Shaders | The core embeds **glslang** and compiles GLSL to SPIR-V on the CPU at runtime (`compileGPUShader`, `#version 460`, SPIR-V 1.6, compute only, cached by source text). |
| Filter-writing tiers | (1) Raw Vulkan: not recommended, and the core cannot track its resources. (2) Exec pools: recommended. (3) `gpudriver.h` `SimpleFilter`: the filter supplies a GLSL **body** (separate int and float variants) using `SRC0(x,y)`/`STORE(v)` macros and a `fillParams` callback, and the driver handles dispatch and specialises per format (C++20, copy into the plugin, no ABI promise). |
| Extensions | The platform's external memory and semaphore export pair, `VK_KHR_portability_subset` where needed, `VK_EXT_shader_atomic_float` when available, and optional f16/i64/f64 features. |
| Known pains (R81) | Exportable memory works differently on Windows and \*nix. On Windows, exporting the same memory twice causes problems, and imported+exported memory counts **twice** against VRAM. |
| Performance notes | CUDA is still faster, because Vulkan lacks some features such as matrix ops without extensions. iGPUs are often slower than the CPU for simple filters. |

---

## 4. Gap-fit: CUDA device framework vs. what a Vulkan device needs

Legend: **Fit** = reusable as is · **Adapt** = generalise the existing code · **New** = has to be written.

| # | Area | Today (CUDA) | Needed for Vulkan | Fit |
|---|---|---|---|---|
| 1 | Device type enum | `DEV_TYPE_CUDA=2`, bit mask | `DEV_TYPE_VULKAN=4`, a script global, and an entry in `DeviceTypesString` | **Fit** |
| 2 | Device registry | `DeviceManager` with `cpuDevice` plus `cudaDevices` and a `switch` | A per-type vector map, or a third vector, plus enumeration at startup. Global `device_id` numbering stays. | **Adapt** |
| 3 | Buffer representation | `Allocate` returns `BYTE*`; a CUDA device pointer supports pointer arithmetic, so plane offsets "just work" | A `VkBuffer` + `VkDeviceMemory` has no host pointer. **Proposal:** one `VkBuffer` per VFB (keeps the current single-allocation, planes-at-offsets layout), with the handle kept in internal `VFBStorage`. `data` holds either the buffer device address (BDA, a 64-bit GPU virtual address that shaders reach with `GL_EXT_buffer_reference`) or an opaque token that must never be dereferenced on the host, as with CUDA today. BDA means a 64-bit build is needed for the Vulkan device (on x86 builds `BYTE*` is 32-bit), which is acceptable. | **New** (core) |
| 4 | Plane, Subframe and Crop offsets | Offsets are pointer arithmetic; Crop skips its align-copy on non-CPU devices | Shaders bind the **whole VFB buffer** and get plane base offset, pitch, width and height as **push constants**. Then Crop and Subframe stay zero-copy and avoid `minStorageBufferOffsetAlignment`. AvsCUDA's `Align()` workaround is then not needed. | **Adapt** |
| 5 | Alignment | `frame_align` is raised to the CUDA texture pitch alignment | Raise it to `max(minStorageBufferOffsetAlignment, 64)` via `GetAlignmentRequirement` | **Fit** |
| 6 | Memory accounting, cache, shrink | Per device | Works as is. `VK_EXT_memory_budget` can be used to pick the default limit. Plan for OOM in `vkAllocateMemory` by falling back to `ShrinkCache` and retrying. | **Fit** |
| 7 | GPU work ordering | Implicit: everything on the default CUDA stream, which is in order | Explicit. Use **timeline semaphores** (core since 1.2): each VFB carries a "ready value" that consumers wait on. A plain `vkQueueSubmit` sequence is not an execution-ordering guarantee. | **New** |
| 8 | Frame reuse safety | The VFB registry hands a freed buffer to the next `NewVideoFrame` immediately. On CUDA this is safe only because everything is serialised on one stream. | A buffer must not be recycled while an earlier submission still reads or writes it. Add a **last-use timeline value per VFB**: the registry skips buffers that are still in flight, or the new producer waits on that value. This is the VS "exec context keeps frames alive" idea. **It is the largest core change.** | **New** |
| 9 | Threading | `SetActiveToCurrentThread` → `cudaSetDevice` | Queue submission needs external sync (a lock per `VkQueue`). Command pools are per thread or per exec context. AviSynth MT (`Prefetch`) calls `GetFrame` from many threads. | **New** |
| 10 | Host↔device transfer | `CUDAFrameTransferEngine` (async memcpy, events, LRU, frame-type props) | A `VulkanFrameTransferEngine` with the same skeleton: a staging buffer pool (host-visible, or ReBAR / device-local+host-visible where available), `vkCmdCopyBuffer` on a transfer queue, and a timeline wait instead of `cudaEvent`. `CreateTransferEngine` gets new pairs. Pinned host memory (`CUDACPUDevice`) corresponds to persistently mapped staging buffers. | **Adapt** |
| 11 | MakeWritable | `#ifdef` branch → `CopyCUDAFrame` | Replace it with a `Device::CopyFrame(dst, src)` virtual (GPU→GPU `vkCmdCopyBuffer`). This also removes the CUDA `#ifdef`. | **Adapt** |
| 12 | ApplyMessage (text on errors) | Download, draw, upload | The same, through generic `Device` download and upload helpers | **Adapt** |
| 13 | Debug overrun checks, Subframe align checks | `device_type == DEV_TYPE_CPU` | Already skipped for non-CPU devices | **Fit** |
| 14 | Script layer | `OnCUDA(c, num_prefetch, device_index)`, `SetMemoryMax(type=)`, `SetDeviceOpt` | `OnVulkan(...)` with the same semantics, `SetMemoryMax(type=DEV_TYPE_VULKAN)`, and a `VulkanDevices()`/`VulkanDeviceName(i)` info function. **AviSynth keeps transfers explicit** (a "Device unmatch" error), unlike VS's implicit insertion. An implicit mode could come later as an option. | **Adapt** |
| 15 | Device-type propagation | `CACHE_GET_DEV_TYPE` hints, Invoke-time check | Reused unchanged. Make the frame-index remappers transparent (§2.4 gap) and add `VULKAN` to Crop's mask. | **Fit** + small fixes |
| 16 | Plugin API | `INeoEnv`: `GetDeviceStream() → void*` (cudaStream), `DeviceAddCallback` | Vulkan needs much more: core handles (instance, physical device, device, queues and families), a dispatch table, frame → (`VkBuffer`, offset, size, ready semaphore/value), marking a frame as produced, frame retention until completion, an exec-pool or submit helper, and a VRAM reservation. **Proposal:** a separate, versioned **C function table** (`avisynth_vulkan.h`, `AVS_VulkanAPI* GetVulkanAPI(int version)`) that works from both the C and the C++ API and is not tied to the unstable `INeoEnv` vtable. This follows VS's `getVulkanAPI`. | **New** |
| 17 | Vulkan loader dependency | CUDA: needs the Toolkit at build time; `cudart_static` linked | Build time needs only Vulkan-Headers (`VK_NO_PROTOTYPES`). At runtime, `vulkan-1.dll` or `libvulkan.so.1` is loaded dynamically (volk or our own loader). **If no loader is found, there are zero Vulkan devices and the CPU path is unaffected.** So `ENABLE_VULKAN` could eventually be ON by default, unlike CUDA. | **New**, low risk |
| 18 | Shader toolchain | nvcc at plugin build time | Two choices. **(a)** Compile GLSL to SPIR-V at plugin build time with `glslc`/`glslangValidator` and use specialization constants for format variants: no runtime dependency, which is best for the first external pack. **(b)** Embed glslang in the core for runtime compilation, as VS does: needed for format-specialised codegen and a future **GPU `Expr`**. Recommendation: (a) first, keep (b) in mind for later. | **New** |
| 19 | Pixel access in shaders | CUDA: native `uchar`/`ushort`/`float` pointers | 8-bit needs `storageBuffer8BitAccess` (or uint32 loads plus unpacking), and 16-bit needs `storageBuffer16BitAccess`. Float32 works natively. The planned **Half (fp16)** format (PR #502) needs `shaderFloat16` + 16-bit storage. Packed RGB24/48 should be handled as uint words, or handled CPU-only at first. | **New** |
| 20 | Multi-GPU | CUDA indices with wrap-around | First version: enumerate all devices and allow `device_index`, but test and document **a single device** (VS made the same choice). | **Adapt** |
| 21 | CUDA ↔ Vulkan interop | n/a | Optional later step: export the VFB memory and timeline semaphore (`VK_KHR_external_memory_win32/fd`, `VK_KHR_external_semaphore_*`) so the old CUDA plugins (KTGMC) could run inside a Vulkan chain without host copies. Mind the R81 Windows caveats (§3). | **New**, optional |
| 22 | Build systems | CMake `ENABLE_CUDA`; the pack is VS2019 msbuild | CMake `ENABLE_VULKAN` in the core, and a **CMake-based** external pack. That gives MinGW/llvm-mingw, Linux, macOS (MoltenVK) and Windows ARM64 at once. | **New** |
| 23 | Testing | Manual scripts | Debug runs with the Khronos validation layer (`VK_LAYER_KHRONOS_validation`) plus a CPU-vs-GPU comparison script for each ported filter (`OnCPU` path vs `OnVulkan` path, max abs diff = 0 for integer formats), similar in spirit to `helper/aarch64_test`. | **New** |

### 4.1 Summary of the fit

- **Reusable skeleton (about 60 % of the concept):** device type bits, per-device allocation, accounting and cache, per-device `AvsCache`, the `OnDevice` filter with its prefetcher and transfer-engine abstraction, Invoke-time device checking, `CACHE_GET_(CHILD_)DEV_TYPE`, and `SetMemoryMax(type, index)`.
- **Hard new parts:**
  1. Opaque GPU buffers instead of a dereferenceable pointer model (§4 #3).
  2. **Explicit synchronisation and frame-lifetime retention** (#7, #8). CUDA got these "for free" from the single default stream.
  3. A real plugin-side Vulkan API (#16).
- **Refactor that helps CUDA too:** move every `#ifdef ENABLE_CUDA` branch in `avisynth.cpp` behind `Device` virtuals (`CopyFrame`, `Download`, `Upload`), and turn `DeviceManager` from a `switch` into a table.

---

## 5. Proposed roadmap

**Phase 0 – Device layer cleanup (core, no Vulkan yet)**
- Add `Device::CopyFrame`/`Upload`/`Download` virtuals, and move `CopyCUDAFrame`, the MakeWritable branch and the ApplyMessage branch behind them.
- Make `DeviceManager` table-driven.
- Make the frame-index remappers (`Trim`, `FreezeFrame`, `DeleteFrame`, `DuplicateFrame`, `Reverse`, `Loop`) device-transparent.
- Check that an `ENABLE_CUDA` build still compiles. CUDA Toolkit availability on this machine is not verified yet.

**Phase 1 – `VulkanDevice` in the core (`ENABLE_VULKAN`)**
- Dynamic loader, instance and device creation, enumeration and selection.
- One `VkBuffer` per VFB (device-local), a per-device timeline, ready and last-use values per VFB, and in-flight-aware reuse in the registry.
- Alignment from device limits.
- Decide on the API floor (see §6).

**Phase 2 – Transfers and script surface**
- `VulkanFrameTransferEngine` (CPU↔Vulkan), `OnVulkan()`, `SetMemoryMax(type=DEV_TYPE_VULKAN)`, device info functions.
- MakeWritable and ApplyMessage through the Phase 0 virtuals.
- A validation-layer clean run of `BlankClip().OnCPU(2).Crop(...).OnVulkan(2)` round-trips.

**Phase 3 – Plugin API**
- `avisynth_vulkan.h`: a versioned C table with handles, dispatch, frame plane info, reads/writes declaration, an exec-pool helper and a VRAM reservation.
- Built-in or SDK `Invert` demo (as an example plugin, mirroring VS's three samples).

**Phase 4 – External pack (CMake, separate repo)**
- Start from **today's** core sources and **not** from the 2018 AvsCUDA copies. Use AvsCUDA kernels only as algorithm references.
- Suggested order, picked so that chains can stay on the GPU:
  1. `Invert`
  2. `Merge`/`MergeLuma`/`MergeChroma`
  3. `AddBorders`, `Turn*`, `FlipVertical`/`FlipHorizontal`
  4. `ConvertBits` (without dithering first)
  5. Resizers: build the coefficient program on the CPU with the existing `resamplingprogram` code, upload it, apply on the GPU (the same split AvsCUDA used)
  6. `Blur`/`Sharpen`, `TemporalSoften`
  7. Runtime functions (`AverageLuma`, `*Difference`): these need a reduction and a host readback, which is a sync point by nature
- Naming: keep the AviSynth names, but delegate the CPU path to the core instead of copying it (§7.3). **Never ship CPU copies of internal filters again.**
- The order, the scope and the explicitly skipped filters are in §7. Shared kernels follow §8.
- **Long-term high-value item:** a GPU `Expr` (RPN → GLSL codegen), which needs runtime glslang (§4 #18-b).

**Phase 5 – Optional**
- CUDA↔Vulkan interop, so KTGMC can run inside a Vulkan chain.
- An implicit transfer insertion mode.

---

## 6. Open questions / decisions to make

1. **Vulkan API floor: 1.3 or 1.4?** *Leaning to 1.4 for VS compatibility (§8).* VS requires 1.4. Vulkan 1.3 already has the main building blocks in core (timeline semaphores and buffer device address since 1.2, synchronization2 in 1.3), while push descriptors and `vkCmdPushConstants2` are core only in 1.4. A 1.3 floor would cover more hardware and drivers; we need to check the actual driver coverage (NVIDIA/AMD/Intel, Qualcomm on Windows ARM64, MoltenVK) before deciding.
2. **Buffer representation:** BDA in `data` (fast, 64-bit only) or an opaque handle plus side lookup (needed only if 32-bit x86 should get a Vulkan device at all).
3. **Allocation granularity:** suballocate VFBs from large `VkDeviceMemory` blocks (needed: Windows caps allocation count, and `maxMemoryAllocationCount` is often 4096) or one allocation per VFB. Suballocation is strongly recommended. The existing VFB registry already reuses buffers by size, which helps.
4. **Shared device with plugins**, or let plugins create their own (VS allows both)? Proposal: the core owns the device, and plugins use its handles.
5. **Single queue or separate compute and transfer queues** for overlapping uploads with compute.
6. **Plugin API shape:** a C table (`GetVulkanAPI(version)`) is the recommendation. Extending `INeoEnv` is the alternative.
7. **Name and scope of the external pack**, and its licence (AvsCUDA was GPL; VS `gpudriver.h` is "free to copy and relicense", which could be borrowed for a `SimpleFilter`-style helper).
8. What happens to the CUDA path long term: keep it as is (experimental), add interop, or retire it once Vulkan covers it.

---

## 7. Filter triage (decided 2026-10-29)

AviSynth is a **filter collection**: a lot of what VS keeps as external plugins (Overlay, Layer, Histogram, Tone…) is
built into the core here, often with very many parameters. **We will not port everything.** The rules:

- Port the **easy** filters first.
- Port the filters that are **really needed**, or whose absence would **break the OnDevice flow**, meaning they
  sit in the middle of typical chains and would force an `OnCPU`/`OnVulkan` round trip.
- Explicitly **skip the difficult and rare ones**. They keep working on the CPU, and a script that needs them on a
  GPU chain wraps them with `OnCPU`/`OnVulkan`, paying one download and upload.

### 7.1 Tiers

**Tier 0 – no pixel work, core-only change (declare device-transparent).** Cost: a `SetCacheHints` line each. Needed so that a chain does not break on trivial filters.

| Filters | Status today |
|---|---|
| `Trim`, `FreezeFrame`, `DeleteFrame`, `DuplicateFrame`, `Reverse`, `Loop`, `ChangeFPS` | **CPU-only by omission**: they answer 0. To fix. |
| `SelectEvery`, `SelectEven`/`SelectOdd`, `SelectRangeEvery`, `Interleave`, `Splice` (`+`, `++`), `AudioDub(Ex)`, `Assume*`, `ComplementParity`, `SeparateFields`/`SeparateRows` (Subframe, zero-copy if shaders take pitch) | Already transparent |
| `ScriptClip`, `ConditionalFilter`/`Select`/`Reader`, `UseVar`, `FrameEvaluate`, `WriteFile*`, `prop*` filters | Transparent, but only while the expressions do not read pixels (see the runtime functions in Tier 2). Frame properties are host-side `AVSMap`, so they need no device work. |
| `Crop`, `CropBottom` | Zero-copy when the new plane offsets satisfy the device offset alignment. Otherwise a GPU copy, the same as CPU `Crop(align=true)`. |
| `Animate`, `ApplyRange` | Transparent if the wrapped filter supports the device. To verify. |
| Audio filters | Not affected: `OnDevice` passes `GetAudio` through on the host. |

**Tier 1 – easy pixel work.** These map onto a small set of shared kernels (§8.2).

| AviSynth filter(s) | Kernel / primitive | VS std counterpart |
|---|---|---|
| `Invert` | point op | `std.Invert` |
| `Merge`, `MergeLuma`, `MergeChroma`, `Dissolve`, `FadeIn*`/`FadeOut*`/`FadeIO*` | weighted blend (weights per plane, per frame) | `std.Merge` |
| `AddBorders`, `Letterbox`, `Grayscale` (planar YUV), `BlankClip`-like fills | buffer fill + plane copy | `std.AddBorders`, `std.BlankClip` |
| `FlipHorizontal`, `FlipVertical`, `TurnLeft`/`TurnRight`/`Turn180` | flip / transpose | `std.FlipHorizontal`/`FlipVertical`, `std.Transpose`, `std.Turn180` |
| `StackHorizontal`, `StackVertical` | plane copies at offsets | `std.StackHorizontal`/`StackVertical` |
| `Extract*`, `PlaneToY`, `UToY`/`VToY`/`YToUV`, `CombinePlanes`, `MergeRGB`/`MergeARGB`, `Show*`, `SwapUV`, `AddAlphaPlane`/`RemoveAlphaPlane` | **plane shuffle**: mostly `vkCmdCopyBuffer` regions, no shader | `std.ShufflePlanes`, `std.SplitPlanes` |
| `Levels`, `Limiter`, `RGBAdjust`, `Tweak` (simple modes), `Subtract`, `ColorKeyMask`, `ResetMask`, `Mask` | point op / LUT, or generated via Expr | `std.Levels`, `std.Limiter`, `std.Lut`/`Lut2`, `std.MakeDiff`… |
| `Blur`, `Sharpen`, `GeneralConvolution` | 3×3 / N×N convolution | `std.Convolution` |
| `ConvertBits` without dither (and ordered dither) | point op | resize/format conversion in VS |

**Tier 2 – needed for the flow, more work.** Do these after Tier 1. They usually appear mid-chain.

| AviSynth filter(s) | Notes |
|---|---|
| Resizers (`*Resize`, `UserDefined2Resize`, `SinPowerResize`, `SincLin2Resize`) | Generate the coefficients on the CPU with the existing `resamplingprogram`, upload them once, and run a generic H/V kernel. This is the same split as AvsCUDA, but based on **today's** core sources. Rare transfer options can stay CPU-only (VS made the same exception). |
| `ConvertToYUV4xx`/`RGB*`/`PlanarRGB*`/`Y*` | Matrix + chroma resample (reusing the resizer kernel) + chroma placement. Do the common matrices and placements first. Error-diffusion dither (Floyd-Steinberg) stays on the CPU: it is serial by nature. |
| Runtime functions: `Average*`, `*Difference*`, `*PlaneMin`/`Max`/`Median`/`MinMaxDifference`, `PlaneMinMaxStats` | A reduction shader plus a small host readback. This is a sync point, but it saves the full-frame download. Maps to `std.PlaneStats`. |
| `TemporalSoften`, `SpatialSoften`, `Weave`/`DoubleWeave`, `SeparateColumns`/`WeaveColumns`/`WeaveRows`, `SwapFields`, `Bob`, `ConvertFPS` | Multi-frame or stride tricks, mostly simple kernels |
| `Expr` | **Tier 2+, highest leverage.** Generate GLSL from the RPN and compile at runtime (VS has a GPU `std.Expr`). Many Tier 1 filters and most `mt_lut`-style script code could then be expressed with it. |
| `Subtitle`/`Info`/`Text`-type overlays, `ApplyMessage` | First version: download → draw → upload (already the CUDA approach). GPU text rendering only if it turns out to matter. |

**Tier 3 – explicitly not ported (CPU only).** They keep working through `OnCPU`/`OnVulkan`.

- `Overlay`, `MultiOverlay`, `Layer` (too many modes and parameters). A small subset could come later as a masked
  blend (VS has `std.MaskedMerge`), but only on demand.
- `Histogram` (all modes), `Tone`, `ColorBars*` and other sources (a source on the CPU plus an upload is fine), `ShowFiveVersions`,
  `PeculiarBlend`, `FixLuminance`, `FixBrokenChromaUpsampling`, `SkewRows`, `MaskHS`, `Pulldown`, the
  `*ReduceBy2` legacy filters (users can use a resizer), `Echo`/`Preroll` and the file sources.

### 7.2 Is the flow complete?

A typical GPU chain is:
**source → `OnCPU` → (deinterlace/denoise plugin) → Crop → resize → convert → Merge/Expr touch-ups → `OnVulkan`**

With Tier 0 + Tier 1 + resizers + ConvertBits/format conversion, that chain stays on the device. The external heavy
lifters (NNEDI3/QTGMC-class, denoisers) are separate projects.

### 7.3 How the pack registers filters (no CPU code duplication)

- Built-ins are also registered under their **canonical name `AviSynth_<name>`** (`BUILTIN_FUNC_PREFIX "AviSynth"`;
  the canonical name is built in `AVSFunction::AVSFunction`, `PluginManager.cpp:306`).
  - *To verify:* that `env->Invoke("AviSynth_Invert", …)` resolves to the internal function while a plugin shadows `Invert`.
- The device is **not known at Create time**. In `src.OnCPU(2).Invert().OnVulkan(2)`, Invert's child is an `OnDevice`
  that reports `DEV_TYPE_ANY`. The decision therefore happens per `GetFrame` (`env->GetDeviceType()`), as in AvsCUDA.
- Pattern:
  1. The pack registers the AviSynth name (e.g. `Invert`).
  2. `Create` builds the core's CPU instance through `Invoke("AviSynth_Invert", args)` and keeps it, plus the Vulkan path.
  3. It reports `CACHE_GET_DEV_TYPE = GetDeviceTypes(child) & (CPU | VULKAN)`.
  4. `GetFrame` forwards to the CPU instance on the CPU device and dispatches the shader on the Vulkan device.
  5. Unsupported parameter or format combinations make the GPU path fail with a clear error at Create time (when
     the clip may run on Vulkan), never silently.
- Scripts then keep using AviSynth names and parameters, with no `vk_` prefixes, and core bugfixes reach the CPU path
  automatically.

---

## 8. VapourSynth compatibility (goal: as close as practical)

Compatibility is targeted at the levels where code can be **shared**: kernels, shaders, the plugin API shape and
frame layout. It is **not** targeted at the script syntax, because AviSynth filter names and parameters stay.

### 8.1 Design choices that follow from it

| Topic | Choice for compatibility | Note |
|---|---|---|
| API floor | **Vulkan 1.4**, the same as VS | The VS samples use push descriptors and `vkCmdPushConstants2`, which are 1.4 core. This closes §6 Q1 unless driver coverage proves a blocker. |
| Device ownership | The core owns the instance and `VkDevice`, plugins get the handles, and plugins may create their own device | Same as VS |
| Device selection | Discrete first, then most VRAM. `device_index` overrides. One GPU tested. | Same as VS default |
| VRAM default | About 2/3 of VRAM on discrete GPUs, conservative on iGPUs. `SetMemoryMax(type=DEV_TYPE_VULKAN)` overrides. | Same as VS `max_vram_cache_size` |
| Frame/plane access | The API returns, **per plane**, `{VkBuffer, offset, size, pitch, readySemaphore, readyValue}`, mirroring `getGPUPlane`/`VSVulkanPlaneInfo`. | VS has one `VkBuffer` per plane, and AviSynth keeps one per VFB. A per-plane descriptor `{buffer, offset}` makes VS-style shaders (one storage buffer binding per plane) portable, as long as plane offsets satisfy `minStorageBufferOffsetAlignment`. The core guarantees that for frames it allocates; Crop/Subframe results that would break it get copied (§7.1 Tier 0). |
| Sync model | Timeline semaphore "ready" pair per plane, and exec pools that **retain read frames until completion** | Same as VS `gpuExecReadsFrame`/`gpuExecWritesPlane`/`gpuExecSubmit`. This also solves gap #8. |
| Plugin API names | Mirror the `VSVULKANAPI` function set and semantics (`getVulkanHandles`, `getVulkanFunctions`, `newGPUVideoFrame`, `getGPUPlane`, `createGPUExecPool`, `gpuExecAcquire`/`ReadsFrame`/`WritesPlane`/`Submit`, `compileGPUShader`, `exportGPUPlane`/`Semaphore`, `reserveGPUMemory`) in a C table | A thin adapter could then compile VS GPU filter code against AviSynth. Dual-host plugins (many plugins already support both hosts) would share the GPU part. *Check the licence before copying any header text (VS core is LGPL); mirroring the design and names is the intent.* |
| Shaders | GLSL `#version 460` compute, compiled at **runtime by glslang in the core** (`compileGPUShader`), cached by source text | Same as VS. This reverses the build-time SPIR-V recommendation in §4 #18 in favour of (b). Cost: glslang is linked statically into the core when `ENABLE_VULKAN` is on. |
| Filter helper | Adopt a `SimpleFilter`-style driver (GLSL body with `SRC0`/`STORE` macros, per-format specialisation, a `fillParams` callback) | VS's `gpudriver.h` is declared free to copy and relicense, so its bodies could be reused one-to-one. |
| Copy-on-write | AviSynth keeps `MakeWritable` semantics (a GPU copy when shared) | A superset of VS. VS-ported code that copies explicitly still works. |
| Transfers | Explicit `OnCPU`/`OnVulkan`, with the "Device unmatch" error | Optional script aliases `GPUUpload()`/`GPUDownload()` could be added for familiarity. VS-style implicit insertion is possible later as an opt-in. |
| Format rules | No variable format or size (AviSynth has none anyway). Multi-input filters need all inputs on the same device (already enforced by the Invoke-time check). | Same as VS |
| CUDA interop | Through exported memory and semaphore handles | Same as VS. Mind the R81 Windows caveats. |

### 8.2 The shared kernel set

The external pack implements about ten primitives, and most Tier 1/2 AviSynth filters become thin parameter
mappers on top of them. These are the same primitives VS std exposes, so the kernels are interchangeable:

1. Plane copy and fill (`vkCmdCopyBuffer` and `vkCmdFillBuffer`, no shader)
2. Point op / LUT, and Expr codegen
3. Weighted merge and masked merge
4. Flip and transpose
5. Convolution (fixed 3×3 and general N×N)
6. Separable resize H/V (coefficients from the core's `resamplingprogram`)
7. Bit-depth and format conversion (matrix + range + ordered dither)
8. Plane statistics reduction (for the runtime functions)
9. Temporal average (for TemporalSoften-like filters)

---

## 9. References

- Core: `avs_core/core/DeviceManager.{h,cpp}`, `avs_core/core/avisynth.cpp` (GetNewFrame/AllocateFrame, MakeWritable, ApplyMessageEx, GetOnDeviceFrame, device globals), `avs_core/core/cache.cpp` (per-device caches), `avs_core/include/avisynth.h` (`AvsDeviceType`, `PDevice`, `INeoEnv`), `avs_core/CMakeLists.txt:268`
- Docs: `distrib/docs/english/source/avisynthdoc/syntax/syntax_internal_functions_global_options.rst`, `FilterSDK/Cplusplus_api.rst` (CACHE_GET_DEV_TYPE), `changelist374.rst:155` (#429)
- CUDA pack: `D:\github\AviSynthCUDAFilters` (`documentation/AvisynthCUDAFilters.txt`, `AvisynthNeoFeatures.txt`, `build_help.txt`, `AvsCUDA/filters/Filters.cu` for the Invert pattern). GitHub: <https://github.com/pinterf/AviSynthCUDAFilters>, original <https://github.com/nekopanda/AviSynthCUDAFilters>
- Issue: <https://github.com/AviSynth/AviSynthPlus/issues/429>
- VapourSynth:
  - <https://www.vapoursynth.com/2026/08/19/experimental-gpu-support/>
  - <https://www.vapoursynth.com/2026/09/16/r80-gpu-support-for-everyone/>
  - <https://www.vapoursynth.com/2026/10/22/r81-vulkan-exportable-memory-is-difficult/>
  - Branch `vukvuk2`: `include/VSVulkan4.h`, `sdk/gpu_invert_example.c`, `sdk/gpu_invert_driver_example.cpp`, `sdk/gpu_cuda_invert_example.cu`
