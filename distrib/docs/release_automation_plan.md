# Plan: one-script Windows release build (XP, Win7, modern x86/x64, ARM64)

Status: PLAN, written 2026-11-22 for a new session. Nothing implemented yet.
Companion documents: `distrib/docs/release_3.7.7_work.md` (release checklist; §4-§7 have the details on
builds, installer script bugs, staging and files-only packs; not repeated here),
`distrib/docs/english/source/avisynthdoc/contributing/release_build_automation.rst` (`build_release.bat`),
`.../contributing/avsplus_external_deps_guide_manual.rst` and `..._arm.rst` (building DevIL, SoundTouch).
macOS is out of scope.

---

## 1. Why: issue #532

https://github.com/AviSynth/AviSynthPlus/issues/532 — 3.7.6 x64 `ImageSource()` crashes with 0xC000001D
(illegal instruction) on a CPU with AVX-VNNI but no AVX-512 VNNI/VL. The faulting instruction is an EVEX
`vpdpbusd` inside the x64 `ImageSeq.dll` (installer and filesonly alike); the 3.7.5 `ImageSeq.dll` works.
AviSynth+ has no such code: it comes from a library linked into ImageSeq. qyot27 pointed to zlib-ng
issue #2485 (https://github.com/zlib-ng/zlib-ng/issues/2485), the reporter confirmed it matches.

Lesson: a fix in a *dependency* (here zlib-ng under DevIL/libpng under ImageSeq) needs a rebuilt plugin and a
new release quickly, and today that is a manual, multi-machine, multi-person job. Goal: one batch file that
builds everything from source, dependencies included, so a hotfix release is a re-run.

To verify first (new session):
- [x] (2026-11-22, see §2.1: modern ImageSeq has DevIL static, XP uses DevIL.dll; zlib(-ng) version still
      to read from the DLL strings) Which build made the 3.7.6 `ImageSeq.dll` (qyot27's, not `build_release.bat`)? Download
      `AviSynthPlus_3.7.6_20261025-filesonly.7z` (into its own empty folder, untrusted data) and list it:
      is DevIL linked statically into ImageSeq (no `DevIL.dll`, which the reporter's "replace only
      ImageSeq.dll" suggests), which zlib(-ng)/libpng version (strings in the DLL).
- [ ] The exact zlib-ng versions affected by #2485 and the fixed one (or: use classic zlib instead).
- [x] (2026-11-22, §2.1: qyot27 builds DirectShowSource, 14.44 and 14.16) The release packs are usually assembled by qyot27, whose flow may differ from the maintainer's
      (pinterf: DirectShowSource is always copied from `release-sample`, never built). From the 3.7.6
      filesonly pack: compare its `DirectShowSource.dll` (size, linker version, date) with
      `release-sample\{x86,x64}\plugins\`, to see whether qyot27 builds it (with which `strmbase.lib`) or
      ships the same copy; likewise which toolset made the other 3.7.6 DLLs (modern = v145? XP = v141_xp?).
      Ask qyot27 for the recipe of the 3.7.6 packs if the binaries do not tell.

---

## 2. Target deliverables (3.7.6 contents + Win7)

3.7.6 release (tag `v3.7.6`, published by qyot27 2026-10-29), Windows assets:

| 3.7.6 asset | Content |
|---|---|
| `AviSynthPlus_3.7.6_20261025.exe` | modern installer (x86 + x64) |
| `AviSynthPlus_3.7.6_20261025_arm64.exe` | Windows on ARM64 installer |
| `AviSynthPlus_3.7.6_20261025_xp.exe` | XP installer |
| `AviSynthPlus_3.7.6_20261025-filesonly.7z` | files without installer (layout: to verify, §1) |

Wanted for the next release (all from one script run):

**Decided 2026-11-22:** as in 3.7.6, the main x86/x64 binaries are **v143 (14.44)**: one build serves Win7
and newer, no separate Win7 installer needed. v145 or ClangCL only as an option of the script
(`MAIN_TOOLSET=v143` default, `v145`, `clangcl`), e.g. for test packs.

| # | Asset | Binaries | Min OS | Installer tool |
|---|---|---|---|---|
| 1+2 | `AviSynthPlus_<ver>_<date>.exe` | v143 14.44 x86 + x64 (option: v145 / ClangCL) | Win7 SP1 | Inno Setup 6/7 |
| 3 | `AviSynthPlus_<ver>_<date>_arm64.exe` | llvm-mingw aarch64 | Win10 1803 on Arm | Inno Setup 6/7 |
| 4 | `AviSynthPlus_<ver>_<date>_xp.exe` or `_xp-filesonly.7z` | v141_xp x86 + x64 | XP SP3 | Inno Setup **5** (6+ cannot target XP) or none |
| 5 | `AviSynthPlus_<ver>_<date>-filesonly.7z` | all of the above as folders | - | 7-Zip |
| 6 | `_vcredist` variants of 1/2/3? | same + VC++ redistributable | | decide (§8) |

### 2.0 The 3.7.6 installers, read from the binaries (2026-11-22)

Correction (2026-11-22): the version in the "Inno Setup Setup Data (x.y.z)" string is the setup *data format*
version, not the compiler release: Inno Setup 5.5.9 writes "5.5.7 (u)" as well, 6.7.4 writes "6.7.0". So 3.7.6 was made
with some 5.5.7..5.6.1 (main, XP) and some 6.3+ (ARM64). make_release now: 5.5.9 (u) for main + XP, 6.7.4 for ARM64;
first run: main 13.5 MB, _xp 32.7 MB (MinVersion 5.1sp3, 3.7.6: 32.1 MB), _arm64 13.8 MB.

Not documented anywhere in the .rst (`release_build_automation.rst` points to `compiling_avsplus.rst` for
"building the installer", which has no such section). From the files (Inno Setup data header strings, PE header):

| Installer | Inno Setup | setup.exe | Notes |
|---|---|---|---|
| `AviSynthPlus_3.7.6_20261025.exe` (main) | **5.5.7 (u)** | x86 | IS5 compiles `MinVersion=5.1sp3` unchanged |
| `AviSynthPlus_3.7.6_20261025_xp.exe` | **5.5.7 (u)** | x86 | same |
| `AviSynthPlus_3.7.6_20261025_arm64.exe` | **6.3.0** | **x86** (machine 14C, subsystem 6.01) | runs under the x86 emulation of Windows on Arm (since Win10 on Arm); no native ARM64 setup.exe exists or is needed |

How the ARM64 installer installs ARM64 files from an x86 setup: `avisynth+_arm64.iss` does not use Inno's 64-bit
install mode (no `ArchitecturesInstallIn64BitMode`); the native side is addressed explicitly: `Flags: 64bit` on
the `{sys}` files (no WOW64 redirection -> native System32, which holds ARM64 DLLs on Windows on Arm),
`Root: HKLM64` for the registry, components guarded by `Check: IsWin64` (true on ARM64 Windows).
`MinVersion=10.0.16299` (Windows 10 1709/1803, the first ARM64 Windows). So Inno Setup 7.1 being x86/x64-only is no
obstacle. -> For make_release: main + XP with Inno Setup 5 (5.5.7/5.6.1) to match 3.7.6 once installed; ARM64 with
the current Inno Setup 6/7.

### 2.1 The 3.7.6 files-only pack, verified (2026-11-22)

All 3.7.6 official assets, as downloaded by the maintainer: `d:\Tape13\Test20160220\GitReleases\Avisynth\3.7.6_20261025_Official`
(compare the new release output against these).

`AviSynthPlus_3.7.6_20261025-filesonly.7z` (19,099,912 bytes, SHA-256 `e7b62735...8b9a`, matches the release
page), listed with 7-Zip, PE headers with `dumpbin`:

```
AviSynthPlus_3.7.6_20261025-filesonly/
  gpl.txt  lgpl_for_used_libs.txt  OFL.TXT
  (3.7.7 adds: sdk/c_loader/  the C API loader samples from distrib/FilterSDK/c_loader, once for all archs)
  html/                      full sphinx HTML build: index.html, avisynthdoc/, _images/, _static/, search,
                             and _sources/ (the .rst sources as .rst.txt, 266 files)
  x86/  x64/                 AviSynth.dll, c_api/ (AviSynth.lib, .exp), include/ (16 headers),
                             plugins/ (ConvertStacked, DirectShowSource, ImageSeq, Shibatch, TimeStretch,
                             VDubFilter), system/ (empty)
  x86-xp/  x64-xp/           the same + system/DevIL.dll
  arm64/                     MinGW prefix layout: bin/AviSynth.dll, include/, lib/AviSynth.dll.a,
                             lib/avisynth/{ConvertStacked,ImageSeq,Shibatch,TimeStretch}.dll (+ .dll.a),
                             lib/pkgconfig/avisynth.pc
```

| Variant | Linker | Subsystem | ImageSeq | Notes |
|---|---|---|---|---|
| x86, x64 ("modern") | **14.44** (v143), built 2026-10-27 | 6.00 | 5.7 MB (x64): DevIL **static** | the main installer's binaries are the 14.44 toolset, not v145 |
| x86-xp, x64-xp | 14.16 (v141_xp), 2026-10-25 | 5.01 / 5.02 | 150 KB + `system/DevIL.dll` (**DLL**) | `DevIL.dll`: the 2017 SourceForge SDK build (linker 14.00, subsystem **6.00**) |
| arm64 | llvm-mingw | - | present (DevIL built for aarch64) | the DLLs use a 7-Zip method the local 7z cannot unpack (ARM64 filter?); `bin/` lists only `AviSynth.dll`: libc++ and libunwind are linked **statically** (qyot27's build), so no runtime DLLs ship. AviSynth+'s own CMake does the same since commit `addb20c4` ("ARM64 (llvm-mingw) now links libc++/libunwind statically") -> `release_3.7.7_work.md` §5.3 (copy libc++.dll/libunwind.dll in the arm64 `.iss`) is obsolete if the release uses that |

Findings:
- **DirectShowSource is built by qyot27**, not copied: x64 14.44 dated 2026-10-27, XP 14.16 dated 2026-10-25
  (the maintainer's `release-sample` copy is from 2025-04-21). So his machine has a `strmbase.lib` for
  x86/x64 (both toolsets).
- **ARM64 tree = `cmake --install` output** (MinGW prefix): `bin/AviSynth.dll`, `lib/AviSynth.dll.a`,
  `lib/avisynth/*.dll` (+ `.dll.a`), `lib/pkgconfig/avisynth.pc`, `include/`. Our `avs_core/CMakeLists.txt`
  installs the same (`avisynth.pc` with `-static` added for MinGW, line ~395/420), plus, new in 3.7.7, the C API
  loader samples in `share/doc/avisynth/examples/c_loader` (line ~413). So the release script produces the
  ARM64 tree with `cmake --install <bld> --prefix <stage>\arm64` instead of copying files, and checks it
  against the 3.7.6 tree (same files + `share/`).
- **"SDK"** in the pack = per variant `include/` + `c_api/` import lib; there is no separate FilterSDK folder.
  New for 3.7.7: the C API loader samples (`distrib/FilterSDK/c_loader`). **Decided 2026-11-22:** one
  top-level `sdk/c_loader/` folder in the files-only pack (next to `html/`, architecture independent, once);
  the ARM64 tree keeps its `share/doc/avisynth/examples/c_loader` from `cmake --install` as well (decided:
  keep the duplicate, the ARM64 tree stays an unmodified install tree).
- **Docs** = the whole sphinx `html/` incl. `_sources/` (that is where the .rst sources are) -> the release
  script needs sphinx (`make html`) and copies `build/html/` as is.
- 3.7.6's modern binaries already use the v143 14.44 toolset (Win7-capable toolset, subsystem 6.00).
  Decided: keep it so, one 14.44 build for Win7 and newer; v145 / ClangCL optional (§2).
- The XP `DevIL.dll` says subsystem 6.00; whether XP loads such a DLL: verify on an XP VM (or rebuild DevIL
  with v141_xp as a DLL / static into the XP ImageSeq, like the other variants).

Decisions still open in `release_3.7.7_work.md` §6.2 / §10 (separate Win7 `.iss` vs `#define`, XP installer
vs files-only, SDK/docs components, ImageSeq scope) carry over.

---

## 3. What exists today

- `avisynth-build-win/build_release.bat` (1081 lines): 9 variants in one run (x86/x64 XP v141_xp, x86/x64
  ClangCL, x86/x64 v145, x86/x64 Win7 v143, ARM64 llvm-mingw), version/date/revision auto-detected
  (`build_info.cmake`), per-variant switches (`BUILD_XP`, `BUILD_CLANG`, `BUILD_V145`, `BUILD_WIN7`,
  `BUILD_ARM64`), isolated `bld_*` dirs, a dev-pack folder tree + `.7z`. Output: a **dev/test pack**, not
  release assets: no installers, no docs, no renaming to the release names.
- Dependencies:
  - **SoundTouch**: built from source by `avisynth-build-win/helpers/makesoundtouch.bat` (5 toolset variants
    into `C:\avsplus_build_deps\{xp-x86-32,xp-x86-64,v143-x86-32,v143-x86-64,mingw-arm64}`). Good model.
  - **DevIL**: NOT built. All x86/x64 variants link against the prebuilt *DevIL Windows SDK 1.8.0*
    (SourceForge zip, DLL-based) at `C:\avsplus_build_deps\DevIL Windows SDK`, and `DevIL.dll` is copied
    next to `ImageSeq.dll`. So the dev build's ImageSeq is a different binary from the 3.7.6 release one
    (static, qyot27's deps), and its zlib/libpng are whatever SourceForge shipped years ago.
    ARM64: no ImageSeq at all.
  - The manual guide (`avsplus_external_deps_guide_manual.rst`) describes building DevIL and its deps
    (zlib, libpng, libjpeg, ...) from source with MSVC + MSys2 tools (pkgconf, meson, autotools, sed, bash),
    by hand, for the XP toolset; the `_arm` guide does the llvm-mingw side from Linux/WSL2.
- Copy-only inputs: `avisynth-build-win/release-sample/` (`DirectShowSource.dll` x86/x64, 14.16 build;
  `imageseq-xp-legacy/` DevIL+ImageSeq for XP). `BUILD_DIRECTSHOWSOURCE=off` because it needs `strmbase.lib`.
- Installers: `distrib/WinInstaller/avisynth+.iss` does not compile with Inno Setup 6 (MinVersion 5.1,
  `WITH_DOCS` .css missing, `WITH_SDK` FilterSDK folder gone), XP redist never installed, ARM64 script lacks
  `libc++.dll`/`libunwind.dll`, no ARM64 staging helper, no Win7 script. Details and fixes:
  `release_3.7.7_work.md` §5-§6.
- Docs: `make html` (sphinx) needed only if `WITH_DOCS`/`WITH_SDK` stay on.
- Local tools present (2026-11-22): VS 2026 (v145, v143 14.44, ClangCL, LLVM), VS 2022 (v141_xp),
  CMake 4.x, Ninja, 7-Zip, Inno Setup 6.2.0, MSys2 (mingw64), llvm-mingw 20261020 ucrt.
  Not checked: Inno Setup 5 (for an XP installer).

---

## 4. Gaps to close

1. **DevIL (+ zlib, libpng, libjpeg, libtiff?, ...) from source, per toolset**, reproducibly, with pinned
   versions, so a #532-type fix is a version bump + re-run. Also for ARM64 (llvm-mingw), so ImageSeq exists
   there too (optional).
   What the guides do today (2026-11-22): `avsplus_external_deps_guide_manual.rst` builds DevIL from
   `github.com/DentonW/DevIL` (1.8.0) **static** (`BUILD_SHARED_LIBS=off`, ILU forced static by `sed`, ILUT
   removed, qyot27's JasPer patch, `iconv` of 4 headers) on top of a static chain: zlib-ng, xz, LCMS2,
   libjpeg-turbo, libpng, jbigkit, deflate, lerc, zstd, libwebp, libtiff, libmng, libsquish, JasPer, OpenEXR;
   all with `v141_xp`, one prefix per arch (`x86-64`, `x86-32`); MSys2 tools (sed, iconv, wget, pkgconf,
   meson) next to MSVC. The `_arm` guide builds the same chain with llvm-mingw from Linux/WSL2
   (`-DCMAKE_CXX_STANDARD=14`). So the release ImageSeq has DevIL inside, with zlib-ng: matches #532.
   **Toolchain:** DevIL is not pure C (OpenEXR/Imath are C++), and static libs carry their toolchain's
   runtime (MinGW libs need libmingwex/libgcc helpers): the chain must be built with MSVC for the MSVC
   variants and with llvm-mingw for ARM64; MinGW-built static libs do not link into an MSVC ImageSeq.
   **Simplification:** static libs from an older MSVC toolset link into newer ones (2015-2026 binary
   compatible), so ONE MSVC chain built with `v141_xp` (x86 + x64) serves XP, Win7 and modern ImageSeq,
   as the guide's single prefix per arch already implies -> two chains in total: MSVC v141_xp, llvm-mingw.
   (Inference from the MSVC compatibility rules; confirm with the first build.)
2. **Static vs DLL DevIL**: decide (the guides and 3.7.6 use static; a DLL would be toolchain-neutral only
   through its C API, but brings its own C++ runtime and XP questions -> keep static). Static (as 3.7.6 apparently, and as macOS) = one `ImageSeq.dll`, no
   `DevIL.dll` in `System`/`plugins`, no DLL-hell with other DevIL users; DLL = what `build_release.bat` and
   the `.iss` (`Output\System\DevIL.dll`) assume today. Whatever is chosen, `.iss` and the dev pack follow.
3. **CPU-dispatch hazard in deps**: zlib-ng (and libjpeg-turbo, libpng's SIMD) pick code paths at run time;
   #532 is such a bug. Options: classic zlib instead of zlib-ng; or zlib-ng with `WITH_RUNTIME_CPU_DETECTION`
   and a fixed version; build flags without AVX-512 (`WITH_AVX512=OFF`, `WITH_AVX512VNNI=OFF`) as a safety net.
   Plus a post-build check (§6 step 8).
4. **Release staging + installers** from the build output (the `.iss` layout, `release_3.7.7_work.md` §6.1),
   for 3 targets as 3.7.6: main (v143, Win7+), ARM64, XP (Inno Setup 5).
5. **Release naming and packaging**: assets named as in §2, `-filesonly.7z` layout matching 3.7.6 (verify),
   SHA-256 list for the release notes.
6. **DirectShowSource**: still copy-only (`release-sample`); optional: build it (needs the DirectShow
   base classes `strmbase.lib`), see `compiling_avsplus.rst`.
   The shipped copies (checked 2026-11-22, `dumpbin`): x86 and x64 only, dated 2025-04-21, linker 14.16
   (`v141_xp`), OS/subsystem version 5.01 / 5.02 (XP), imports `VCRUNTIME140.dll` + UCRT, no `MSVCP140`
   (runs with any newer runtime); copied unchanged into the XP, Win7 and modern variants. No ARM64 build.
   CMake does not restrict it to Intel (`plugins/CMakeLists.txt`: only `WIN32` + `BUILD_DIRECTSHOWSOURCE`;
   the Intel-only check is for VDubFilter/VFAPIFilter); the blocker is `strmbase.lib`, whose default path is
   the Windows SDK 7.1 samples (x86/x64). ARM64 would need the base classes built with llvm-mingw first
   (Windows on Arm has DirectShow); unknown whether they compile with MinGW. Optional side project.
7. **Docs** (only if the installer ships them): `make html`.

---

## 5. Design: one entry point, staged, resumable

**`build_release.bat` stays as it is** (the dev/test build: 9 variants incl. ClangCL, prebuilt DevIL SDK,
dev-pack folder + `.7z`). The full release gets its **own script next to it**; the two co-exist and do not
share build directories or output folders, so a dev build and a release build never overwrite each other.

`avisynth-build-win/make_release.bat` (new), with its own build stage (release variants only) and its own
`bld_rel_*` dirs and `release-out\` output; each stage can be skipped and re-run alone (a hotfix re-runs only
what changed):

```
make_release.bat [stages] [tag]
  stage deps      build all external deps from pinned sources into C:\avsplus_build_deps\<toolset-arch>\
                  (SoundTouch: makesoundtouch.bat as is; DevIL chain: new makedevil.bat)
                  DevIL itself is built from source too, together with its dependencies
                  (zlib -> libpng -> libjpeg(-turbo) -> (libtiff ...) -> DevIL), never taken prebuilt
  stage build     its own CMake calls for the release variants (XP v141_xp x86/x64, main v143 x86/x64 —
                  or v145 / ClangCL with MAIN_TOOLSET —, ARM64 llvm-mingw with static libc++/libunwind),
                  against the self-built deps; the CMake options are taken over from build_release.bat
                  (same flags per variant), not by calling it
  stage check     binary checks (§6 step 8)
  stage stage     copy into distrib\WinInstaller\{x86,x64,x86win7,x64win7,arm64}\Output (+ arm64 prefix tree)
  stage docs      sphinx make html (only if the installers include docs)
  stage installer ISCC for modern, win7, arm64 (+ ISCC 5 for xp, or the xp files-only pack)
  stage pack      -filesonly.7z (+ xp), release names, SHA256SUMS.txt
```

Options inside the batch (CONFIGURATION block at the top, overridable from the environment, like the
`BUILD_*` switches of `build_release.bat`):

```
set DEPS_BUILD=auto      auto: build a dependency only when its prefix lacks the pinned version
                               (a stamp file per prefix, e.g. deps_stamp.txt with the versions it was built from)
                         all:  rebuild every dependency from source (clean prefixes first)
                         off:  use the prefixes as they are (fail if missing)
set DEVIL_BUILD=1        1: DevIL and its whole chain from source (default for a release)
                         0: no ImageSeq (e.g. a quick core-only test run)
set DEVIL_LINK=static    static | shared  (decision §4.2; the .iss staging follows it)
set ZLIB_IMPL=zlib       zlib | zlib-ng    (decision §4.3)
```

Principles:
- **Everything from source, DevIL included**: no prebuilt SDK zip in the release route (the SourceForge
  DevIL SDK stays only in `build_release.bat`, the dev build).
- **Pinned sources**: a `deps_versions.txt` (or variables at the top) with the git tag/commit or tarball +
  SHA-256 of every dependency. A hotfix = change one line, run `deps` + `build` + later stages.
- **DevIL chain: one prefix per toolchain family and arch**: MSVC `v141_xp` x86 and x64 (serves XP, Win7,
  modern: older static libs link into newer toolsets, not the other way round) and llvm-mingw aarch64.
  SoundTouch keeps its five prefixes from `makesoundtouch.bat` as they are.
- **Windows host only**: the ARM64 chain is built with the Windows llvm-mingw (as `build_release.bat` does
  for the core), not the Linux/WSL2 route of the `_arm` guide; the `sed`/`iconv`/`wget` steps of the guides
  are done by the script (PowerShell or the MSys2 tools, decide).
- **No MSys2 shell dependency** for the Windows deps where avoidable: CMake builds for zlib(-ng), libpng,
  libjpeg-turbo, DevIL (DevIL 1.8.0 has a CMake build under `DevIL/`); MSys2 only if a dep has no CMake
  build. pkgconf only if TimeStretch still needs it (check).
- **Log per stage** in the release folder; stop on the first error with the stage named.
- Everything runs on one Windows x64 machine (ARM64 is cross-compiled with llvm-mingw, as now).

---

## 6. Steps (for the new session)

1. Verify §1 (3.7.6 filesonly content, ImageSeq static or not, zlib-ng version), and check out DevIL's
   current state (upstream DevIL 1.8.0 is from 2017; is there a maintained fork in use by qyot27?
   Ask / look at the macOS build recipe in `posix.rst`).
2. Decide static vs DLL DevIL (§4.2), zlib vs zlib-ng (§4.3), and the dependency set DevIL is built with
   (PNG, JPEG, TIFF, ... which formats ImageSeq must read/write: see `imageseq.rst`).
3. Write `helpers/makedevil.bat`: zlib -> libpng -> libjpeg(-turbo) -> (libtiff) -> DevIL itself, all from
   pinned sources, per toolset/arch, into the deps prefixes, with a version stamp per prefix (for
   `DEPS_BUILD=auto`). Model on `makesoundtouch.bat`; called by the `deps` stage of `make_release.bat`
   according to `DEPS_BUILD` / `DEVIL_BUILD` / `DEVIL_LINK` / `ZLIB_IMPL`, and runnable alone.
   Test each prefix with a minimal ImageSeq build.
4. Write the build stage of `make_release.bat` (release variants, own `bld_rel_*` dirs), linking ImageSeq
   against the self-built deps prefixes; `build_release.bat` is not changed (it keeps the SourceForge
   `DEVIL_SDK`). Add ImageSeq to the ARM64 release variant if the llvm-mingw DevIL chain builds.
   Shared pieces that both scripts may use: `build_info.cmake` (version/date/revision), the
   `C:\avsplus_build_deps` prefixes (SoundTouch, later DevIL), `release-sample\` (copy-only DLLs).
   If the per-variant CMake options of the two scripts should not drift apart, a small shared
   `variants.cmd` (option sets per variant) can be factored out later; not part of the first version.
5. Fix the installer scripts (`release_3.7.7_work.md` §5: E1-E3, XP redist; ARM64 runtime DLLs not needed
   with static libc++, §2.1), the XP installer with Inno Setup 5 as 3.7.6 (§7a; no separate Win7 installer,
   the main build is Win7-capable), write the ARM64 staging (from `cmake --install`, §2.1).
6. Write `make_release.bat` with the stages of §5, calling 3-5.
7. Dry run for the current master as a "3.7.7-test" (no tag), compare the asset list and the
   filesonly layout with 3.7.6.
8. **Binary checks** (stage `check`), at least:
   - every DLL loads on the oldest target OS it claims (XP and Win7 VMs, if available; otherwise
     `dumpbin /imports` for API-set / missing imports, and the PE `MajorSubsystemVersion`);
   - **no EVEX/AVX-512 instructions outside AviSynth's own `*_avx512*.cpp` objects**: disassemble
     `ImageSeq.dll`/deps (`dumpbin /disasm` or llvm-objdump) and grep for `zmm`/EVEX-only mnemonics such as
     `vpdpbusd` with zmm/xmm EVEX forms — this would have caught #532;
   - ARM64: `libc++.dll`/`libunwind.dll` imports satisfied by the package;
   - a smoke script per variant (`helper/test/test.avs`, `ImageSource` on a PNG) where the host can run it.
9. Document: a new section (or page) for `make_release.bat` next to `release_build_automation.rst`, which
   keeps describing the dev build; the deps guide gets the scripted route first, the manual one as background.

---

## 7. Hotfix scenario (what #532 would have needed)

With the above: bump zlib-ng (or switch to zlib) in the pinned versions ->
`make_release.bat deps build check stage installer pack 3.7.6.1` (or only ImageSeq: a `plugins-only`
pack: `ImageSeq.dll` per arch + a note), upload. Decide whether a plugin-only hotfix pack is an accepted
release form (faster, no installer) — it would have been enough for #532.

---

## 7a. Decisions (2026-11-22)

- **Do everything as qyot27 did for 3.7.6** (§2.1 is the reference: layout, variants, toolsets, contents),
  **plus the SDK additions** (`sdk/c_loader/`, §2.1). Concretely:
  - main x86/x64: v143 14.44 (v145 / ClangCL only as a script option);
  - XP: an `_xp.exe` **installer** as in 3.7.6 (-> Inno Setup 5 needed, not installed yet) and the
    `x86-xp`/`x64-xp` folders in the files-only pack;
  - no `_vcredist` variants;
  - ImageSeq: DevIL static in the main and ARM64 builds, `DevIL.dll` next to the XP ImageSeq (as 3.7.6:
    `x86-xp/system/DevIL.dll`, `x64-xp/system/DevIL.dll`);
  - ARM64: ImageSeq included, libc++/libunwind static, the tree from `cmake --install`;
  - DirectShowSource: **built** (as qyot27 did), x86/x64 main and XP;
  - docs: the sphinx `html/` (incl. `_sources/`) in the files-only pack; installers: as 3.7.6's installers
    (check what `AviSynthPlus_3.7.6_20261025.exe` installs);
  - the DevIL dependency set: as the guide (qyot27 wrote it).
- **zlib-ng** stays: the problem of #532 is fixed upstream (issue comments). Pin a fixed release and keep the
  post-build EVEX check (§6 step 8) as a guard.
- **No plugin-only hotfix packs**; a hotfix is a full re-run of the stages that changed (§7).
- **Runs only on the maintainer's machine** (pinterf); others do not run it. Paths may be machine-specific
  (configuration block at the top), no portability effort beyond that.
- **strmbase.lib** (DirectShow base classes), found 2026-11-22 on that machine:
  `C:\Program Files\Microsoft SDKs\Windows\v7.1\Samples\multimedia\directshow\baseclasses\Release_MBCS\strmbase.lib`
  and `...\x64\Release_MBCS\strmbase.lib` (built 2023-12-02) = the default path of
  `plugins/DirectShowSource/CMakeLists.txt`. To check: which toolset built them (a lib built with v143 cannot
  be linked into the v141_xp XP build; then build the base classes once more with v141_xp). The Windows 10/11
  SDKs (`Windows Kits\10\Lib\<ver>\um\{x86,x64,arm64}\strmbase.lib`) also have a `strmbase.lib`, incl. arm64:
  unverified whether it is the same base classes lib usable with the plugin's headers (would open an
  ARM64 DirectShowSource; not in scope, 3.7.6 had none).
- **Inno Setup 5** (for the XP installer) to install on the release machine (last version 5.6.1, unicode).
- **Inno Setup versions (decided 2026-11-22):** 5.6.1 unicode for the main and XP installers (3.7.6 used 5.5.7;
  https://files.jrsoftware.org/is/5/innosetup-5.6.1-unicode.exe), 6.x for ARM64 (3.7.6: 6.3.0); stay on 5.6.1
  until a later feature is needed. What 6.x/7.x would mean for our scripts: XP needs 5.x (6.0 dropped XP);
  6.x compiles `avisynth+.iss` with deprecation warnings only (`IsComponentSelected` x6, `FileCopy` since 6.4);
  7.0 removed `EnableFsRedirection` (used twice in `avisynth+.iss`, lines ~701/716 -> rewrite with
  `{sysnative}` / `ExecWithNativeSysDir`); no ARM64 install mode in 6.x/7.x (the x86 setup + `64bit` flags way
  stays). The only real gain of moving: setup.exe hardening (6.3 DLL-preloading protection, 6.6 random temp
  names, 6.7 RedirectionGuard). `make_release.ps1` uses `C:\Program Files (x86)\Inno Setup 5\ISCC.exe` when
  present, else Inno Setup 6 with a warning (XP installer then MinVersion 6.1sp1, i.e. not for XP).
  Windows 7: still supported by the current releases (7.1.1, 6.7.4, 2026-10-28): isinfo lists Windows 7 / Server
  2008 R2; MinVersion valid values "6.1 or higher", default 6.1sp1. Old-downloads page: 6.2.2 = last for Vista /
  Server 2008, 5.6.1 = last for 2000 / XP / Server 2003; no "last version for Windows 7" yet.

## 7b. First full run (2026-11-22, tag `test`, uncommitted scripts)

`make_release.bat -Tag test` (stages deps build check docs pack, then installer): 14 min for all five variants.
- Checks passed: subsystem 5.01/5.02 (XP), 6.00 (main), ARM64 imports only Windows + UCRT, the #532 guard
  (main x86/x64 ImageSeq: 66 vpdpbusd, 22 of them VEX = the fixed AVX-VNNI path).
- Files-only pack vs the official 3.7.6 pack: **identical layout**, every binary/header/lib in the same place; only
  differences are the intended 3.7.7 ones (`avisynth_c_loader.h` no longer in `include`, the C loader samples in
  `sdk/c_loader/` and the ARM64 `share/doc/avisynth/examples/c_loader/`); html 975 files (3.7.6: 686, docs grew).
- ImageSeq round trip (png/jpg/tif/jp2/bmp/dds) of the self-built static chain = 3.7.6 hashes, x64 and x86.
- Installers (Inno Setup 6.2.0 fallback, IS5 not installed yet): main 14.6 MB, `_xp` 33.7 MB, `_arm64` 13.3 MB
  (3.7.6: 48.6 / 32.1 / 11.7 MB). **Open:** 3.7.6's main installer is ~34 MB larger: most likely it contains a
  VC++ redistributable (the script default `WITH_VC_REDIST_XP` = the 14.27 x86+x64 pair, ~29 MB; ours passes
  `NO_VC_REDIST`). Note: 14.27 is older than the 14.44 toolset of the main build, so if a redistributable goes into
  the main installer it should be 14.44 (`WITH_VC_REDIST` + the 14.44 file names), not the XP one.
- Installer contents, listed with innounp 2.71.4 (github.com/jrathlev/InnoUnpacker-Windows-GUI; innounp 0.50 cannot
  read IS 6.3+): 3.7.6 main = the **14.44** VC++ pair (13,953,392 / 25,635,768 bytes = `VC_redist_14.44.35211.0.*`,
  installed as `VC_redist.x86/x64.exe`), docs, SDK, no DevIL in {sys}; 3.7.6 `_xp` = the 14.27 pair (qyot27's files
  dated 2020-08-20, other builds than the repo's 2021-12-03 ones of the same 14.27.29114.0), DevIL.dll in {sys}; 3.7.6
  `_arm64` = no redistributable, docs + SDK. make_release now does the same (main: `WITH_VC_REDIST` +
  `VcRedistX86/X64` = the 14.44 files; XP: script default). `.iss` fixed: XP redistributable was never run
  (`IncludeVcRedist()` tested only `WITH_VC_REDIST`; files kept their versioned names while `[Run]` starts
  `VC_redist.x86.exe`) -> now true for both, `DestName` given. Main installer now 44.1 MB (3.7.6: 48.6 MB).
- **Build type:** 3.7.6 DLLs are **RelWithDebInfo** (debug directory: `...\avs_core\RelWithDebInfo\AviSynth.pdb`):
  x64 AviSynth.dll 13.3 MB, `.text` 0xA31000, plus `.00cfg`/`.tls`; ours Release: 7.1 MB, `.text` 0x51B000
  (`/Ob2` vs `/Ob1`, and `/DEBUG` turns `/OPT:REF`/`/OPT:ICF` off). PDBs not shipped in 3.7.6. Decide: Release (now),
  RelWithDebInfo as 3.7.6, or Release + PDB (`/Zi`, `/DEBUG /OPT:REF /OPT:ICF`) kept locally or as a separate asset.
- Not done yet: installing the installers (needs a VM: Win7 SP1, XP, Windows on Arm), Inno Setup 5.6.1 run,
  a docs page for make_release (release_build_automation.rst sibling), commit split.

## 8. Open questions for the user

1. ~~Win7 as a separate installer?~~ Decided 2026-11-22: one v143 14.44 main build (as 3.7.6), v145 /
   ClangCL optional.
2. ~~XP: installer or files-only?~~ Installer as 3.7.6 (+ the files-only folders), §7a.
3. ~~`_vcredist` variants?~~ No, as 3.7.6.
4. ~~DevIL static or DLL?~~ As 3.7.6: static (main, ARM64), `DevIL.dll` for XP (§7a).
5. ~~ImageSeq for ARM64?~~ Yes, as 3.7.6.
6. ~~DirectShowSource?~~ Built, as 3.7.6; `strmbase.lib` toolset to check (§7a).
7. ~~Docs/SDK in the installers?~~ As 3.7.6's installers (check their content), plus `sdk/c_loader/` in the pack.
8. ~~Plugin-only hotfix packs?~~ No.

All decided (2026-11-22). Still to find out (not decisions): what the 3.7.6 installers install (docs? SDK?),
which toolset built the local `strmbase.lib`, the pinned (fixed) zlib-ng release, Inno Setup 5 install.
