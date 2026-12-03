# AviSynth+ 3.7.7 release — working checklist (DRAFT)

Working notes for the 3.7.7 release, carried over from the 3.7.6 checklist
(file renamed 2026-11-14). The background sections (redistributables, installer
script findings) were checked against the tree on 2026-10-25 and re-checked on
2026-11-14; the compile errors quoted here were reproduced with `ISCC.exe` 6.2.0.

Status legend: **[x]** done/verified · **[ ]** to do · **[?]** open question

---

## 0. Where 3.7.6 ended, scope of 3.7.7

**3.7.6 was released on 2026-10-29** (tag `v3.7.6` = `523370a3` "Bump to
v3.7.6", builds dated 20261025). GitHub release assets:

| Asset | Note |
|---|---|
| `AviSynthPlus_3.7.6_20261025.exe` | modern installer |
| `AviSynthPlus_3.7.6_20261025_arm64.exe` | Windows on Arm |
| `AviSynthPlus_3.7.6_20261025_xp.exe` | XP **installer** (not files-only, as planned below) |
| `AviSynthPlus_3.7.6_20261025-filesonly.7z` | |
| `AviSynthPlus_3.7.6_20261025_macOS_15.0+_arm64.pkg` / `-filesonly.tar.xz` | macOS |

Not shipped with 3.7.6, so still open for 3.7.7: the **Win7** installer and the
**`_vcredist`** variants.

- [?] The `.iss` scripts in the repo are **unchanged since 3.7.6** (still
      `MinVersion=5.1sp3`, `WITH_DOCS`/`WITH_SDK` on, see §5), yet the 3.7.6
      installers exist. Find out which script/ISCC version made them (an
      `_xp.exe` needs Inno Setup 5) and commit those script changes.

3.7.7 changes so far: `changelist377.rst` (Overlay/Layer/Subtitle/Text chroma
kernels, the Expr fixes, the POSIX export list, the v143 mutex define, ...),
interface **V14.1** (`AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION = 1`: `_Range` /
`_ColorRange` frame properties).

Windows deliverables (plan, as for 3.7.6):

| # | Deliverable | Built with | Minimum OS |
|---|-------------|-----------|------------|
| 1 | Installer, "modern" | MSVC 14.5x (v145, VS2026) | Win10 |
| 2 | Installer, "Win7" | MSVC 14.44 (v143, VS2022) | Win7 SP1 |
| 3 | Installer, "ARM64" | llvm-mingw aarch64 | Win10 on Arm / Win11 on Arm |
| 4 | XP | MSVC v141_xp | XP SP3 |

**XP and Inno Setup:** Inno Setup 6/7 cannot produce an XP installer (XP
support was dropped in 6.0.0 and the compiler hard-rejects `MinVersion` below
6.0). 3.7.6 still shipped an `_xp.exe`, so either keep that way (Inno Setup 5)
or switch XP to files-only (XP users install an older installer, then overwrite
the files). Long term the Win7 build may replace the XP builds entirely.

---

## 1. Where things live

```
avs_core/core/version.h.in ............ the version number (3.7.6 -> 3.7.7)
CMakeLists.txt ......................... reads the version from version.h.in
                                       (CMAKE_PROJECT_VERSION), no edit needed
avisynth-build-win/build_release.bat .. 9-variant automated dev build
avisynth-build-win/build_info.cmake ... auto-detects version/date/revision
avisynth-build-win/current-dev-release/  output of the dev build (+ .7z packs)

distrib/WinInstaller/avisynth+.iss ..... x86 + x64 installer script
distrib/WinInstaller/avisynth+_arm64.iss  ARM64 installer script
distrib/WinInstaller/update_git_rev.ps1  writes git_rev.ini (version/tag/rev)
distrib/WinInstaller/git_rev.ini ......... generated, git-ignored
distrib/WinInstaller/x86| x64| arm64/ ... build output staging dirs (git-ignored)
distrib/WinInstaller/Translations/*.isl . installer translations (2020 vintage)

distrib/Prerequisites/ .................. VC++ redistributable .exe files
distrib/Readme/readme_history.txt ...... the change log shipped with the install
distrib/docs/english/ .................. sphinx sources; `make html` -> build/html
distrib/docs/english/source/avisynthdoc/changelist377.rst   3.7.6 -> 3.7.7 list
distrib/ColorPresets, Examples, Icons, FilterSDK docs
```

---

## 2. Version bump

- [ ] `avs_core/core/version.h.in`: `AVS_BUGFIX_VER 6` → `7`
      (this is the only source edit for the version; CMakeLists.txt picks it up)
- [x] Interface version: `AVISYNTH_INTERFACE_VERSION` stays `14`,
      `AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION` is `1` (V14.1, 2026-11-09).
      At release, check that `avisynth.h` / `avisynth_c.h` name it "3.7.7".
- [ ] `distrib/docs/english/source/conf.py`: `version`/`release` are still `'3.7'`
      → maybe `'3.7.7'`
- [ ] `distrib/Readme/readme_history.txt`: turn the head entry
      `20261110 3.7.6.rXXXX (pre 3.7.7)` into the 3.7.7 release entry

### The installer gets its version from the *git tag*, not from version.h.in

`update_git_rev.ps1` derives `Version` from `git describe --abbrev=0 --tags`,
and `IsRelease` from `git name-rev --tags HEAD`. Consequences:

* the tag **must exist before the installers are compiled**, otherwise
  `git_rev.ini` says `Version=3.7.6`, `IsRelease=False` and the output is named
  `AviSynthPlus-r<rev>-master-g<hash>.exe`;
* the tag and `version.h.in` must agree, otherwise the installer's
  "AppVerName" and the DLL's reported version differ.

Order: bump version → commit → tag `v3.7.7` → build → compile installers.

---

## 3. VC++ redistributables (`distrib/Prerequisites`)

The redistributable must be **the same or newer** than the toolset that built
the DLLs, and it must itself run on the target OS. A newer redistributable runs
older-built DLLs (v14 is backward compatible since VS2015); the reverse is what
breaks (§3.1).

Toolset → PE linker version of the built DLLs (measured on the local builds):

| Build | Toolset | PE linker version | MSVCP140.dll (STL) used? |
|---|---|---|---|
| modern | v145 (VS2026, default toolset) | **14.51** | yes |
| Win7 | v143 (VS2022 17.14) | **14.44** | yes |
| XP | v141_xp | 14.16 | yes |
| ARM64 | llvm-mingw | – | no (libc++/libunwind) |
| ClangCL (dev only) | ClangCL | 14.0 | yes |

### 3.1 The `std::mutex` change (toolset 14.40 / VS2022 17.10)

Since **14.40 (VS2022 17.10, May 2024)** `std::mutex` has a `constexpr`
constructor (MS STL issue 4730, "by design"):

* a module built with **14.40 or newer** crashes with an **access violation at
  the first mutex lock** if the loaded `msvcp140.dll` is **older than 14.40**;
* a module built with an older toolset works with any newer `msvcp140.dll`.

`_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR` restores the old construction. **Since
3.7.7 the CMake build defines it for every v143 STL build** (commit `f8cfccb4`) (MSVC, clang-cl and
IntelLLVM; detected from `_MSVC_STL_VERSION == 143`), so the Win7 build also
runs on an older, already installed runtime. v145 builds don't get it: they are
Win10+ only, where the runtime is current anyway.

It affects the AviSynth+ core, which uses `std::mutex` (`DeviceManager.cpp`,
the frame cache, the prefetcher) and imports `MSVCP140.dll`.

| Module | Toolset | Imports | Needs runtime ≥ 14.40? |
|---|---|---|---|
| `AviSynth.dll` (core), modern | 14.51 | `MSVCP140.dll` | **yes** |
| `AviSynth.dll` (core), Win7 | 14.44 | `MSVCP140.dll` | no (define above) |
| `ImageSeq.dll` | 14.16 (XP) / 14.44+ | `MSVCP140.dll` | XP: no; modern: yes; Win7: no |
| `TimeStretch.dll` | 14.44 | `VCRUNTIME140.dll` only | no |
| `DirectShowSource.dll` (release-sample) | 14.16 | `VCRUNTIME140.dll` only | no |
| `imageseq-xp-legacy\ImageSeq.dll` (release-sample) | 14.16 | `MSVCP140.dll` | no |

⇒ The 14.16-built XP pack and release-sample DLLs run with any runtime from
14.27 on, including 14.44 / 14.51. Applying the XP pack on a newer machine is
safe as far as the runtime goes.

#### Why 14.44 and not 14.38 for the Win7 build

1. The **redistributables from 14.50 (VS2026) on require Windows 10**: the
   toolset and the STL no longer target Windows 7/8/8.1, and the STL calls
   Windows 8+ APIs (`GetSystemTimePreciseAsFileTime`, `WaitOnAddress`)
   unconditionally. They cannot be installed on Windows 7.
2. The **last redistributable that works on Windows 7 is 14.44.35211**
   (jpsdr, 2025-12-23), and it needs **KB2999226** (the Win7/8.1/Server 2012
   UCRT update).
3. 14.44 is the newest toolset that still targets Windows 7, and a
   **14.44-built binary + the 14.44 redistributable runs on Windows 7 /
   Server 2008 R2**, verified in the field ("Windows 7 Builds
   (x64-win7-19.44.35221-17.14) — Tested and working on Windows Server 2008
   R2 x64", Doom9, 2026-02-09). A 14.38 build has no advantage: with the
   mutex define, the 14.44 build runs on pre-14.40 runtimes as well.

⇒ **Win7 build = toolset 14.44, redistributable 14.44.35211, KB2999226
required on the target machine.**

### 3.2 Which redistributable goes into which installer

| Installer | Core toolset | Redistributable | File version (checked 2026-10-25) | Download |
|---|---|---|---|---|
| modern (Win10+) | 14.51 | VS2026 | **14.51.36247.0** | `https://aka.ms/vc14/vc_redist.{x86,x64,arm64}.exe` |
| Win7 | 14.44 | VS2022 17.14 | **14.44.35211.0** | `https://aka.ms/vs/17/release/vc_redist.{x86,x64}.exe` |
| ARM64 | llvm-mingw (UCRT) | none needed (the x64/ARM64 MSVC redist is useless for MinGW binaries) | – | – |
| XP (files only) | 14.16 | 14.27.29114.0 (last XP-capable, **pre-break**, matches the 14.16 build) | already in the folder | see `keep.me` |

Important points:

* **Matching rule: the *minor* version is what matters, not the build number.**
  A 14.44-built DLL is happy with any 14.44.x redistributable, and 14.44.35207
  / 14.44.35211 / 14.44.35221 are the same thing ABI-wise — the build numbers
  just move forward with the servicing updates. The same holds for the
  toolset: the locally installed 14.44.35207 and the field-tested 14.44.35221
  are interchangeable for this purpose.
  So the rule is: **redistributable minor version ≥ toolset minor version**,
  and **the whole 14.44 line is interchangeable** — provided it still runs on
  the target OS (§3.1).
* Because **not every old redistributable is still downloadable**, the
  practical rule is: *take the newest version that is still obtainable in the
  right minor line*. For 14.44 that is what the
  `https://aka.ms/vs/17/release/vc_redist.{x86,x64}.exe` permalink serves
  today (14.44.35211.0); for the modern build it is
  `https://aka.ms/vc14/vc_redist.{x86,x64,arm64}.exe` (14.51.36247.0).
  **Re-download and re-check the file version at release time** — the
  permalinks move forward.
* The **current "latest" redistributable (14.51) only supports Windows 10/11**
  ("The latest version of the Visual C++ v14 Redistributable included with
  Visual Studio 2026 supports only: Windows 10 and 11, Windows Server
  2016/2019/2022/2025"). It must **not** be put into the Win7 installer.
* The Win7 redistributable is the **VS 2022 17.14** one
  (`aka.ms/vs/17/release/...` → 14.44.35211.0) — exactly the version named
  as "the last working Windows 7 redistributable" on Doom9 and verified in
  the field on Server 2008 R2.
* **KB2999226** must be installed on the Win7/Server 2008 R2 target machine
  for the 14.44 redistributable to work. Consider a note (or a runtime check)
  in the Win7 installer.
* The toolset installed here is **14.44.35207** (VS2022 Professional;
  `VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt`), the field-tested
  one was 14.44.**35221** — the same 14.44 minor, so the same ABI and the
  same redistributable; only the servicing level differs. The local
  `msvc_1444.cmake` pins 14.44.35207 accordingly.
* "14.50" is the *first* VS2026 toolset; the toolset actually installed here
  is **14.51.36231** (the DLL linker version says 14.51), and the matching
  redistributable is 14.51.36247.0.
* The x64 redistributable package contains the ARM64 binaries as well, but for
  the ARM64 installer use the dedicated `vc_redist.arm64.exe` (the arm64 .iss
  already references `..\Prerequisites\VC_redist.arm64.exe`).
* Verify the version after downloading: Explorer → Properties → Details →
  File version. The toolset of a DLL can be checked the same way: the PE
  header's *linker version* equals the toolset version (14.44 / 14.51 / …).

- [x] Download into `distrib/Prerequisites/`:
      `VC_redist.x86.exe` (14.51), `VC_redist.x64.exe` (14.51),
      `VC_redist_14.44.35211.0.x86.exe` / `VC_redist_14.44.35211.0.x64.exe` (14.44),
      `VC_redist.arm64.exe`
      → **name them so the two redistributable generations cannot be mixed up**
      **→ done 2026-10-25**, all from the version-pinned blob URLs, all with a
      valid Microsoft Authenticode signature:

      | File | Version | Bytes | Used by |
      |---|---|---|---|
      | `VC_redist.x86.exe` | 14.51.36247.0 | 6 941 536 | modern x86 installer |
      | `VC_redist.x64.exe` | 14.51.36247.0 | 18 731 856 | modern x64 installer |
      | `VC_redist.arm64.exe` | 14.51.36247.0 | 11 870 816 | *(not needed — the ARM64 build is MinGW, see §3.3)* |
      | `VC_redist_14.44.35211.0.x86.exe` | 14.44.35211.0 | 13 953 392 | Win7 x86 installer |
      | `VC_redist_14.44.35211.0.x64.exe` | 14.44.35211.0 | 25 635 768 | Win7 x64 installer |
      | `VC_redist_14.44.35211.0.arm64.exe` | 14.44.35211.0 | 11 722 336 | *(not needed)* |
      | `VC_redist_14.27.29114.0.x86.exe` | 14.27.29114.0 | 14 286 536 | XP users' initial install |
      | `VC_redist_14.27.29114.0.x64.exe` | 14.27.29114.0 | 14 849 992 | XP users' initial install |
- [x] The 14.44 redistributables are named by version (like the XP ones);
      `keep.me` describes the naming and the runtime history (2026-11-14)
- [ ] **Re-check** the latest `VC_redist.{x86,x64,arm64}.exe` version at
      release time; it was 14.51.36247.0 on 2026-10-25
- [ ] Keep the XP redistributables (14.27.29114.0) as long as XP builds are made
- [x] `.gitignore`: added `distrib/Prerequisites/VC_redist_14.44.35211.0.{x86,x64,arm64}.exe`
      and `VC_redist.arm64.exe`
      (`VC_redist.x86.exe` / `VC_redist.x64.exe` were already ignored)

### 3.3 Direct download links

The `aka.ms` permalinks are the easy way, but they **move**: they always
serve the newest release of that line, so `aka.ms/vs/17/release/…` will
eventually point at a newer 17.x redistributable — and a newer 17.x
redistributable may no longer install on Windows 7. The links below are the
resolved, **version-pinned** blob URLs for exactly **14.44.35211.0** (the
"last working Windows 7 redistributable"), verified on 2026-10-25:

```
x64:
https://download.visualstudio.microsoft.com/download/pr/990c720a-46ce-4dc7-87b9-c2eb615d34b9/CC0FF0EB1DC3F5188AE6300FAEF32BF5BEEBA4BDD6E8E445A9184072096B713B/VC_redist.x64.exe

x86:
https://download.visualstudio.microsoft.com/download/pr/990c720a-46ce-4dc7-87b9-c2eb615d34b9/0C09F2611660441084CE0DF425C51C11E147E6447963C3690F97E0B25C55ED64/VC_redist.x86.exe

ARM64:
https://download.visualstudio.microsoft.com/download/pr/d7450eb5-03e1-436d-9e7e-deb5fe4759b3/5139E1440C3A20B92153A4DB561C069A0175AAF76C276C3E5B6F56099EDCF4B0/VC_redist.arm64.exe
```

All three report file version **14.44.35211.0** (25.6 MB / 13.3 MB / 11.2 MB).

The permalinks they came from (use these for the *modern* build, and keep
them for convenience):

```
VS2022 17.x  -> 14.44.35211.0   https://aka.ms/vs/17/release/vc_redist.{x86,x64,arm64}.exe
VS2026       -> 14.51.36247.0   https://aka.ms/vc14/vc_redist.{x86,x64,arm64}.exe
VS2019 16.x  -> 14.29.30156.0   https://aka.ms/vs/16/release/vc_redist.{x86,x64}.exe
VS2017 15.x  -> 14.16.27052.0   https://aka.ms/vs/15/release/vc_redist.{x86,x64}.exe
```

**Do it like this:** download the 14.44 files **now**, keep a copy in
`distrib/Prerequisites/`, and ship *those* — do not re-download at release
time from the permalink, or the Win7 installer may silently get a
redistributable that no longer runs on Windows 7.

> Note on the ARM64 redistributable: the Windows-on-Arm AviSynth+ build is
> **MinGW** (llvm-mingw, UCRT) and uses **no MSVC runtime at all** — it needs
> `libc++.dll` + `libunwind.dll` (§5.3), not `VC_redist.arm64.exe`. So the
> ARM64 installer should **not** bundle the MSVC ARM64 redistributable;
> `WITH_VC_REDIST` is better left off in `avisynth+_arm64.iss`.

---

## 4. Builds needed

> Plan for a single-script release build (deps incl. DevIL from source, installers, packs; prompted by
> issue #532): `distrib/docs/release_automation_plan.md` (2026-11-22). The sections below stay the detail
> reference it builds on.

`avisynth-build-win/build_release.bat` produces the dev-build variants; the
installer needs a slightly different staging layout (see §6).

| Installer | `build_release.bat` variant | CMake build dir | Toolset |
|---|---|---|---|
| modern x86 | `x86-19.5x` (v145) | `bld_v145_x86` | 14.5x |
| modern x64 | `x64-19.5x` (v145) | `bld_v145_x64` | 14.5x |
| Win7 x86 | `x86-win7-19.44-17.14` (v143) | `bld_win7_x86` | 14.44 |
| Win7 x64 | `x64-win7-19.44-17.14` (v143) | `bld_win7_x64` | 14.44 |
| ARM64 | `arm64-mingw-clang-23.1.4` | `bld_lm_arm64` | llvm-mingw |
| XP (files only) | `x86-xp`, `x64-xp` | `bld_xp_x86`, `bld_xp_x64` | 14.16 |

The Win7 variant is pinned to the **14.44** toolset by two independent
places — keep them in sync:

* `avisynth-build-win/build_release.bat`: `WIN7_MSVC_VER=19.44`,
  `WIN7_TV=17.14`, and the CMake call `-G "Visual Studio 18 2026" -T "v143"`
  (which resolves to the newest installed v143 = 14.44.35207);
* the older helper scripts in `avisynth-build/`:
  `msvc_2022_win7_cleanfirst.bat` (points `VCTOOLS_PATH` at
  `…/VC/Auxiliary/Build/14.44.17.14`), `msvc_2026_win7_cleanfirst.bat`
  (VS2026 generator + `-T v143`), and `msvc_1444.cmake` (toolchain file
  pinning `…/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64`).

Locally installed (check with
`VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt`):

```
VS 2022 Professional  -> 14.44.35207   (v143)   <- the Win7 toolset
VS 2026 Community     -> 14.52.37025   (v145)   <- the modern toolset (14.51.36231 on 2026-10-25)
```

(The Doom9 field test used 14.44.**35221** — same 14.44 minor, same ABI, so
the same 14.44 redistributable applies.)

- [ ] `build_release.bat` with `BUILD_XP=1` (needs VS2022 + the v141_xp
      component) — the XP builds take ~1 h each
- [ ] The ClangCL variants are **not** needed for the release (only for the
      dev/beta builds) → `set BUILD_CLANG=0`

Extra files that the build does **not** produce but the installer needs:

- [ ] `DevIL.dll` → `Output\System\DevIL.dll` (from the DevIL SDK,
      `C:\avsplus_build_deps\DevIL Windows SDK\lib\<arch>\Release\DevIL.dll`).
      The build copies it next to ImageSeq.dll in the dev pack, but the
      installer script wants it in `Output\System`.
- [ ] `DirectShowSource.dll` → `Output\Plugins\`. The release script builds
      with `BUILD_DIRECTSHOWSOURCE=off` (it needs extra SDK setup); take it
      from `avisynth-build-win/release-sample/x64|86/plugins/`.
      The copy there is a **14.16** build, but it imports `VCRUNTIME140.dll`
      only (no STL) → the mutex change does not affect it, it can be
      shipped as is. Rebuilding it with 14.44/14.51 is still preferable
      (one toolset family per release), but it is *not* a blocker.
- [ ] For the XP pack only: `plugins\imageseq-xp-legacy\` (legacy DevIL
      bundle, 14.16 + DevIL 14.0) from `release-sample`. It imports
      `MSVCP140.dll`; built with the old toolset it runs with any newer
      runtime, but it is the XP variant of the plugin.

---

## 5. The installer scripts — what is broken today

`distrib/WinInstaller/avisynth+.iss` **does not compile** with Inno Setup 6/7
(still true on 2026-11-14: the scripts are unchanged since 3.7.6, see §0).
Reproduced locally:

```
> "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" avisynth+.iss
Compiler engine version: Inno Setup 6.2.0
Error on line 89 in ...\avisynth+.iss: Minimum NT version specified by MinVersion
must be at least 6.0. (Windows 2000/XP/Server 2003 are no longer supported.)
Compile aborted.
```

### 5.1 Hard errors (must be fixed before any build)

| # | Where | Problem | Fix |
|---|---|---|---|
| E1 | `avisynth+.iss:89` | `MinVersion=5.1sp3` — rejected by IS 6+ | `MinVersion=6.1sp1` (Win7) / `10.0` (modern) — see §6 |
| E2 | `avisynth+.iss:194` | `WITH_DOCS` is on → `Source: "..\docs\*.css"` — **no .css file exists anywhere in `distrib/docs`** → *"No files found matching …\..\docs\*.css"* | drop the line, or point it at the built HTML's `_static` |
| E3 | `avisynth+.iss:207` | `WITH_SDK` is on → `Source: "..\FilterSDK\*"` — the folder was **removed in 2021** (commit `d8f71966` *"docs: remove old FilterSDK html/directory"*) → *"No files found matching …\..\FilterSDK\*"* | point it at `..\docs\english\build\html\avisynthdoc\FilterSDK\*` (like the arm64 script does) or turn `WITH_SDK` off |

With `MinVersion` fixed and `WITH_DOCS`/`WITH_SDK` off, the script compiles
cleanly (only cosmetic warnings: `ignoreversion` on files installed to `{sys}`,
`IsComponentSelected` renamed to `WizardIsComponentSelected`, missing
`PlugPage*` custom messages in the non-English `.isl` files).

### 5.2 Silent bug: the XP redistributable is never installed

`IncludeVcRedist()` (bottom of the script) returns `True` **only** when
`WITH_VC_REDIST` is defined:

```pascal
function IncludeVcRedist(): boolean;
begin
  #ifdef WITH_VC_REDIST
  Result := True;
  #else
  Result := False;
  #endif
end;
```

but the `WITH_VC_REDIST_XP` branch of `[Files]` also uses that `Check:` → with
only `WITH_VC_REDIST_XP` defined the redistributable is **not copied and not
run**. Additionally the `[Files]` line copies it under its versioned name
(`VC_redist_14.27.29114.0.x86.exe`) while `[Run]` executes
`{app}\VC_redist.x86.exe` → the names do not match either.

Fix: make `IncludeVcRedist()` true for both defines and give the XP file a
`DestName: "VC_redist.x86.exe"`.

### 5.3 The ARM64 script does not ship the MinGW C++ runtime

> Probably obsolete (2026-11-22): commit `addb20c4` links libc++/libunwind statically into the ARM64 build,
> and the 3.7.6 ARM64 pack (qyot27) has no runtime DLLs either. Re-check the imports of a fresh ARM64
> build; if none, nothing to ship. See `release_automation_plan.md` §2.1.

Verified with the import table of the locally built ARM64 binaries:

```
AviSynth.dll      imports: libunwind.dll            (libc++ is static)
ConvertStacked.dll imports: libc++.dll, libunwind.dll
Shibatch.dll       imports: libc++.dll, libunwind.dll
TimeStretch.dll    imports: libc++.dll, libunwind.dll
```

`avisynth+_arm64.iss` installs **none** of them → on ARM64 Windows the core
DLL fails to load ("libunwind.dll not found"). `build_release.bat` copies both
DLLs into the dev pack, but the installer script has to do it as well:

```pascal
Source: "{#BuildDir64}\usr\aarch64-w64-mingw32\bin\libunwind.dll"; DestDir:{sys}; Components: main\avs64; Flags: 64bit ignoreversion
Source: "{#BuildDir64}\usr\aarch64-w64-mingw32\bin\libc++.dll";   DestDir:{sys}; Components: main\avs64; Flags: 64bit ignoreversion
Source: "{#BuildDir64}\usr\aarch64-w64-mingw32\bin\libc++.dll";   DestDir:{code:GetAvsDirsPlus|PlugPlus64}; Components: main\avs64; Flags: ignoreversion
Source: "{#BuildDir64}\usr\aarch64-w64-mingw32\bin\libunwind.dll"; DestDir:{code:GetAvsDirsPlus|PlugPlus64}; Components: main\avs64; Flags: ignoreversion
```

(3.7.5 and 3.7.6 shipped ARM64 installers: check whether they contain these
DLLs, i.e. whether the scripts used for them differ from the repo.)

### 5.4 ARM64 staging tree is not produced by any script

`avisynth+_arm64.iss` expects an llvm-mingw-style prefix:

```
distrib/WinInstaller/arm64/usr/aarch64-w64-mingw32/
    bin/AviSynth.dll        <- bld_lm_arm64/avs_core/AviSynth.dll
    bin/libc++.dll          <- %LLVM_MINGW_ROOT%\aarch64-w64-mingw32\bin\
    bin/libunwind.dll
    lib/avisynth/*.dll      <- bld_lm_arm64/plugins/<Plugin>/<Plugin>.dll
    lib/*.a                 <- AviSynth.dll.a (+ libc++/libunwind import libs)
    include/*               <- avs_core/include + generated version.h/arch.h
```

The Ninja/ARM64 build has no `Output\` tree (the `Output` copy is an MSVC
`POST_BUILD` step), so this tree has to be assembled by hand or by a small
helper script. **TODO: write that helper** (it is the same job the ARM64
section of `build_release.bat` does for the dev pack).

Also note: `avisynth+_arm64.iss:32` fails to compile while the DLL is missing
(`Invalid file name`) — the `BuildDate` macro reads the file's timestamp, so
the staging tree must exist *before* compiling.

### 5.5 Other (cosmetic) findings

* `MinVersion=10.0.16299` in the arm64 script = Windows 10 1803 — the first
  ARM64-capable Windows release. Keep it.
* Inno Setup supports Windows 11/10 on Arm and can install ARM64
  applications (`isinfo.php`: *"Support for every Windows release since 2006,
  including … Windows 11 on Arm, Windows 10 on Arm"* / *"The x64 and Arm64
  architectures are both supported"*). The **compiler itself** is x86/x64
  only, so the ARM64 installer is an x64 program that runs on Windows on Arm
  under x64 emulation — which is exactly what `avisynth+_arm64.iss` does
  (it deploys the aarch64 DLLs to `{sys}` / `plugins64+`).
* The `.isl` translations are from 2020 and lack the `PlugPage*` custom
  messages → the plugin-directory page falls back to English. Cosmetic, but the
  installer UI is half-English in the other 9 languages.
* `Translations/*.isl` + `gpl-*.txt`: the license texts for the non-English
  languages are from 2020 as well.

---

## 6. Producing the installers

### 6.1 Staging the build output

The `.iss` expects this layout (relative to `distrib/WinInstaller/`):

```
x86/Output/AviSynth.dll
x86/Output/System/DevIL.dll
x86/Output/Plugins/*.dll
x86/Output/include/*        (SDK component only)
x86/Output/c_api/*          (SDK component only)
x64/...same...
```

`Output/` is created by the MSVC build itself (`POST_BUILD` xcopy into
`${CMAKE_BINARY_DIR}/Output`), so staging = copy `<builddir>/Output` over
`distrib/WinInstaller/x86/Output` (resp. `x64/Output`), then add
`DevIL.dll` → `Output/System/` and `DirectShowSource.dll` → `Output/Plugins/`.

For the second (Win7) installer the same script cannot be reused as is — it
needs a second staging pair (`x86win7/`, `x64win7/`) or a second `.iss`.

### 6.2 The script variants to produce

| Output | Script | `BuildDir32/64` | `MinVersion` | Redistributable |
|---|---|---|---|---|
| `AviSynthPlus_3.7.7_<date>.exe` | `avisynth+.iss` | `x86`/`x64` (v145, 14.51) | `10.0` | none (user must have it) |
| `AviSynthPlus_3.7.7_<date>_vcredist.exe` | `avisynth+.iss` | `x86`/`x64` (v145, 14.51) | `10.0` | `WITH_VC_REDIST` → 14.51 |
| `AviSynthPlus_3.7.7_<date>_win7.exe` | **new** `avisynth+_win7.iss` | `x86win7`/`x64win7` (14.44) | `6.1sp1` | none |
| `AviSynthPlus_3.7.7_<date>_win7_vcredist.exe` | **new** `avisynth+_win7.iss` | `x86win7`/`x64win7` (14.44) | `6.1sp1` | `WITH_VC_REDIST` → 14.44 |
| `AviSynthPlus_3.7.7_<date>_arm64.exe` | `avisynth+_arm64.iss` | `arm64` (llvm-mingw) | `10.0.16299` | `WITH_VC_REDIST` → `VC_redist.arm64.exe` |

The redistributable file names in `distrib/Prerequisites/` must be
distinguishable, because the two generations are **not** interchangeable
(§3.1/§3.2): e.g. `VC_redist.x64.exe` (14.51) vs
`VC_redist_14.44.35211.0.x64.exe` (14.44).

**The Win7 script does not exist yet.** It is a copy of `avisynth+.iss` with:
`BuildDir32`/`BuildDir64` pointing at the win7 staging dirs, `MinVersion=6.1sp1`,
`WITH_VC_REDIST` on, `WITH_VC_REDIST_XP` off, and the redistributable file
names pointing at the 14.44 ones. Same `AppId` → an upgrade over an existing
3.7.x install replaces the files in place.

Alternatively: one script with a `#define` switch for the build dir +
`MinVersion` + redist names. Less duplication, but the "which binary is in
this installer" question becomes invisible in the script — a separate file per
target is easier to review.

- [ ] Decide: separate `avisynth+_win7.iss` vs. a `#define` switch

### 6.3 Compiling

Run `ISCC` **from `distrib/WinInstaller`** — `update_git_rev.ps1` writes
`git_rev.ini` into the current directory, and the `.iss` reads it from the
script directory:

```
cd c:\Github\AviSynthPlus\distrib\WinInstaller
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" avisynth+.iss
```

* ISCC is available at `C:\Program Files (x86)\Inno Setup 6\ISCC.exe` (6.2.0);
  the current release is **Inno Setup 7.1.0** — either is fine (min OS is
  Win7 SP1 for both; IS 7 keeps the same `MinVersion` default).
* `OutputDir={#BuildDir32}\..` → the exe lands in `distrib/WinInstaller/`.
  Rename it to the release asset name afterwards (the `OutputBaseFilename`
  from the script is only `AviSynthPlus_3.7.7` when `IsRelease=True`).
* `Compression=lzma2/ultra` + `SolidCompression=yes` → the compile takes a
  few minutes.

### 6.4 Smoke test before publishing

- [ ] Install the modern installer on a Win10/11 x64 box; check that
      `AviSynth.dll` landed in `System32`, the plugins in `plugins64+`,
      `AVISYNTH_SDK_PATH` is set (if the SDK component is on)
- [ ] Install the Win7 installer and check it on an actual Win7 SP1 box
      (the whole point of the v143 build)
- [ ] Install the ARM64 installer on Windows 11 on Arm; check that
      `libc++.dll`/`libunwind.dll` are where the loader looks for them
- [ ] Uninstall → the legacy AviSynth 2.5 backup/restore path should still work
- [ ] Run `helper/test/test.avs` (or a minimal script) against the installed core

---

## 7. Files-only packs

- [ ] `AviSynthPlus_3.7.7_<date>_xp-filesonly.7z` — the `x86-xp` + `x64-xp`
      variant folders of the dev build (AviSynth.dll + plugins + headers).
      Contents: the library and the plugins only. (3.7.6 shipped an `_xp.exe`
      installer instead, see §0.)
- [ ] Optionally `AviSynthPlus_3.7.7_<date>-filesonly.7z` — the modern
      x86+x64 binaries without an installer (shipped with 3.7.5 and 3.7.6).
- [ ] The XP users need the **14.27.29114.0** VC++ runtime, installed once by
      the *previous* release's installer. Say so explicitly in the release notes.
- [x] ~~Warning about applying the XP pack on a newer runtime~~: not needed.
      The 14.16-built XP pack runs with any newer runtime (§3.1).

---

## 8. Documentation (the `.rst` side)

- [ ] `distrib/docs/english/source/avisynthdoc/changelist377.rst` — the
      "Changes from 3.7.6 to 3.7.7" list. Check that it is linked from
      `overview.rst`, and review it against what actually ships.
- [ ] `distrib/Readme/readme_history.txt` — the same content in plain text;
      this is the file the installer ships (`{app}\readme_history.txt`).
      Its head entry is currently `20261110 3.7.6.rXXXX (pre 3.7.7)`.
      Per the project's changelog convention: state what is done, no
      "was broken before" narration for new features.
- [ ] Build the HTML documentation (needed by the installer when `WITH_DOCS`
      is on):
      ```
      cd distrib\docs\english
      pip install sphinx
      make html          (or: sphinx-build -b html source build/html)
      ```
      `distrib/docs/english/build/` is **git-ignored** → it has to be built
      locally on the release machine.
      Note: `make html` only builds English; the other languages in the
      installer are disabled anyway (only `en` is active).
- [ ] `conf.py`: `version`/`release` `'3.7'` → `'3.7.7'` (optional)
- [ ] `distrib/Examples/`, `distrib/ColorPresets/` — check that nothing is
      stale (they are shipped by the installer)

---

## 9. Tagging and the GitHub release

- [ ] Commit the version bump, then tag:
      ```
      git tag -a v3.7.7 -m "AviSynth+ 3.7.7"
      ```
      (the tag must exist **before** compiling the installers — §2)
- [ ] Asset names, following the 3.7.5/3.7.6 convention
      (`AviSynthPlus_<version>_<date>[_suffix].exe`):

      | Asset | 3.7.6 equivalent |
      |---|---|
      | `AviSynthPlus_3.7.7_<date>.exe` | `AviSynthPlus_3.7.6_20261025.exe` |
      | `AviSynthPlus_3.7.7_<date>_vcredist.exe` | none (3.7.5 had one) |
      | `AviSynthPlus_3.7.7_<date>_win7.exe` | new |
      | `AviSynthPlus_3.7.7_<date>_win7_vcredist.exe` | new |
      | `AviSynthPlus_3.7.7_<date>_arm64.exe` | `..._arm64.exe` |
      | `AviSynthPlus_3.7.7_<date>_xp.exe` or `_xp-filesonly.7z` | `..._xp.exe` |
      | `AviSynthPlus_3.7.7_<date>-filesonly.7z` | `...-filesonly.7z` |
      | macOS `.pkg` + `-filesonly.tar.xz` | `..._macOS_15.0+_arm64...` |

- [ ] Release notes text: keep the 3.7.5/3.7.6 structure — a short description
      followed by the suffix legend
      (`_arm64` = native Windows on Arm, `_vcredist` = VC++ runtime bundled,
      `_win7` = Windows 7 compatible, `_xp` = Windows XP,
      `-filesonly` = no installer)
- [ ] macOS assets (`.pkg` + `tar.xz`) — **not covered here**, needs a macOS
      build machine
- [ ] The Windows-on-Arm installer is the *only* one that runs on Arm; there
      is no separate ARM64 CPU build of the installer itself (Inno Setup has
      no native ARM64 compiler)

---

## 10. Open questions

0. [?] How were the 3.7.6 installers made (§0)? Commit the scripts used.
1. [?] Is a **separate Win7 installer** really wanted, or should the Win7
     build replace the modern one in the single installer (i.e. one installer
     that runs everywhere from Win7 up)? The v143 build works on Win10/11 too,
     so a *single* Win7-compatible installer would cover everything except
     ARM64 — at the price of not using the newest MSVC. **Decide before
     building.**
2. [?] Do we still ship the XP redistributable in `distrib/Prerequisites`?
     (If XP = files only, the XP users get the runtime from the *old*
     installer; the files are then only needed for the initial XP install.)
3. [?] Should the SDK component (`WITH_SDK`) be enabled? It needs the
     `FilterSDK` source folder, which no longer exists → point it at the
     built HTML, or ship the headers only.
4. [?] Should the docs (`WITH_DOCS`) be enabled? It needs a local sphinx
     build and a `.css` source that does not exist.
5. [?] Is `ImageSeq`/`DevIL` in scope for the release? It is the only plugin
     with an external binary dependency.
6. [?] Do we need a `filesonly` pack for the modern build, or only for XP?
7. [?] `Translations/*.isl` (2020) — update or leave as is?
8. [?] Rebuild `DirectShowSource.dll` with the release toolset (14.44/14.51)
      instead of shipping the 14.16 copy from `release-sample`? It is
      ABI-safe as is (no STL import), but one toolset family per release is
      cleaner — and `build_release.bat` sets `BUILD_DIRECTSHOWSOURCE=off`
      precisely because the plugin needs extra Windows SDK setup
      (`strmbase.lib`).

---

## 10A. Done: Format / double_to_string shortest form for powers of two

- [x] Fixed after 3.7.6 (commit `15fb8652` "Format: shortest number form for
      powers of two (one digit too many)"); found in the masktools2 port.

---

## 10B. To fix: Expr JIT % (fmod) is wrong for |x/d| >= 2^24 (found with masktools2) — still open

Found 2026-10-31. Test: `d:\github\masktools\_work\frames\fmodtest.py` (Windows: the installed AviSynth.dll, built 2026-10-23, after 3dfa6e70 "JIT % (fmod) is now exact";
Linux x64: the v3.7.6 tag (523370a3) built in WSL, GCC 13: the same 628 wrong cases, the same values): 4096 float32 pairs, quotient |x/d| from 0.01 to
3e9, every seventh x an exact multiple of d; reference: exact `math.fmod` (the fmod of two float32 values is a
float32 value, no rounding).

- [x] C path (`std::fmod`, also the constant folding in `calculateTwoOperands`): exact in all 4096 cases.
- [x] JIT SSE2 and AVX2 (`FMOD_PS`, `FMOD_PS_AVX`): exact in every case with |x/d| < 2^24, as its comment says.
- [ ] JIT SSE2 and AVX2: **wrong in all 628 cases with |x/d| >= 2^24**, also with the wrong sign and |r| > |d|:

  | x | d | x/d | exact | JIT |
  |---|---|---|---|---|
  | -2073028.0 | 0.0611443035 | -3.39e7 | -0.0321616568 | -0.0933059603 |
  | 52435044.0 | 1.5440601110 | 3.40e7 | 0.9650924206 | -0.5789676905 |
  | 7307065344.0 | 212.2010193 | 3.44e7 | 61.61737061 | -150.5836487 |

  JIT and C (optSSE2=false / optAVX2=false, or a platform without JIT) give different frames.

**Cause.** `q = trunc(|x|/|d|)` in float. From 2^24 on, a float quotient is a multiple of 2 or more, so the
float division can be off by more than one unit of q. Then r = |x| - q*|d| is outside [0, |d|), and the single
`r < 0: r += |d|` correction is not enough. From 2^31 on, `cvttps2dq` also gives 0x80000000 (INT_MIN).

When it matters: 16 bit integer pixels (up to 65535) need |d| < 0.0039 for 2^24; float clips with huge values
or tiny divisors. Rare, but the result is silently wrong, with no NaN or other sign of the error.

**Possible fix.** Do the quotient in double: qd = trunc((double)|x| / (double)|d|) is off by at most one while
q < 2^29 (relative error of the double division 2^-53). qd has at most 29 significant bits and |d| has 24, so
qd*|d| (53 bits) and r = |x| - qd*|d| are exact in double. Then correct in both directions
(r < 0: r += |d|; r >= |d|: r -= |d|). That makes the result exact up to |x/d| < 2^29 (about 5.4e8).
Trunc in double without `cvttpd2dq` overflow: SSE4.1 `roundpd` (imm 3) or the 2^52 magic-number trick.
Above 2^29: either a scalar `fmodf` fallback for the lanes where |x/d| >= 2^29 (rare, a branch on a movemask),
or document the limit in expr.rst.
Speed (verification by session avisynthplus-d1): do not put every `%` on the double path. Keep the float path
(exact below 2^24), add a `cmpps(|q| >= 2^24)` + `movemask` check, and branch to the double path only when a lane
needs it. A scalar `fmodf` fallback from the JIT needs register saving, but matches the C path exactly.
Verified by avisynthplus-d1 with a C model of FMOD_PS / FMOD_PS_AVX: the three table rows reproduce; over 2M random
pairs SSE2 and AVX2 are wrong in the same cases: 0 below 2^24, 25% in 2^24..2^26, 85% in 2^26..2^29, ~100% above.
The double-quotient fix is exact up to 2^29, then wrong in 20% (2^29..2^31) and 70% (>= 2^31).

**Docs (expr.rst).** Line 248-250 describes `%` (fmod, sign of x, d == 0 gives NaN) and the 2^24 limit. Reword
"inaccurate": above 2^24 the result can have the wrong sign and |r| > |d|. masktools2: up to 2.2.30 its `%` rounded
both operands to the nearest integer and took the integer remainder (5.7 % 2.2: 6 % 2 = 0, Expr 1.3); the next
masktools2 (2.3.0, commit 32b4eb7) computes `fmod` in double, as Expr but exact everywhere. The remaining difference
is precision (Expr: float, and the JIT limit above). "Compared to MaskTools" already says float vs double: at most
add a pointer to the `%` limit there; it matters for masktools2's `use_expr`.

---

## 10C. Done: CMake with Ninja + MSVC (cl.exe) — found with AVSMeter

Fixed 2026-11-22 (uncommitted at the time of writing): both items below, verified with a Ninja + MSVC configure in a
Native Tools environment (Build type Release in CMakeCache, 126 compile lines with /EHa only, none with /EHsc or
/Od), the VS generator and the MinGW build dir reconfigure unchanged. Changelog: "Build environment".

Found 2026-11-14 while adding the CMake build to AVSMeter (`D:\github\AVSMeter\CMakeLists.txt`,
which has the fixes below, verified there with Ninja x64/x86 and the VS generator). Not yet
re-checked on AviSynth+ itself (CMakeLists.txt as of `f8cfccb4`).

- [x] **Silent Debug build.** For MSVC, CMake initializes `CMAKE_BUILD_TYPE` to `Debug` for
      single-config generators (Ninja, NMake) during `project()`. The `if(NOT CMAKE_BUILD_TYPE)`
      Release fallback (CMakeLists.txt ~185, after `project()` at line 83) therefore never fires:
      `cmake -G Ninja` without `-DCMAKE_BUILD_TYPE` gives an unoptimized `/Od /RTC1 /MDd` build
      (it prints "Build type: Debug"). The comment above it ("CMake defaults to -O0, ... not
      visible in CMakeCache") is true for GCC/Clang only. Fix: set the default *before*
      `project()`, as a cache entry:
      `if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_GENERATOR MATCHES "Visual Studio|Multi-Config|Xcode")`
      `set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)`. Then it is visible in
      CMakeCache as well, for GCC too.
- [x] **D9025 `overriding '/EHs' with '/EHa'`** (the FIXME at CMakeLists.txt ~505). The default
      `CMAKE_CXX_FLAGS` contains `/EHsc`; `target_compile_options(... /EHa)` comes later on the
      command line. The VS generator maps both to one project setting and hides the conflict,
      Ninja passes both to cl.exe. Fix: after `project()`, for MSVC (and clang-cl):
      `string(REPLACE "/EHsc" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")`. Verified with
      `cmake --build <dir> -v`: only `/EHa` remains, no D9025.
- [x] **Target platform with Ninja.** `CMAKE_VS_PLATFORM_NAME` and `CMAKE_GENERATOR_PLATFORM` are
      empty; `CMAKE_SIZEOF_VOID_P` follows the vcvars environment (vcvars32 → 4, x86 PE with
      LARGEADDRESSAWARE). AviSynth+ already falls back to it (~216); nothing to do.

---

## 11. Useful commands

```bat
rem --- version bump
rem     avs_core/core/version.h.in:  AVS_BUGFIX_VER 6 -> 7

rem --- dev build (all variants)
cd /d c:\Github\AviSynthPlus\avisynth-build-win
set BUILD_XP=1
set BUILD_CLANG=0
build_release.bat

rem --- docs
cd /d c:\Github\AviSynthPlus\distrib\docs\english
make html

rem --- installer
cd /d c:\Github\AviSynthPlus\distrib\WinInstaller
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" avisynth+.iss

rem --- check what a DLL imports (ARM64 runtime deps)
rem     dumpbin /imports AviSynth.dll

rem --- which toolset built a DLL?  the PE linker version == toolset version
powershell -NoProfile -Command "$b=[IO.File]::ReadAllBytes('AviSynth.dll');$pe=[BitConverter]::ToInt32($b,0x3C);$o=$pe+24;''+$b[$o+2]+'.'+$b[$o+3]"
rem     -> 14.51 / 14.44 / 14.16 ...
```

---

## 12. Sources

* Inno Setup system requirements: <https://jrsoftware.org/isinfo.php>
* Inno Setup 6 revision history (XP dropped in 6.0.0, MinVersion default 6.1sp1):
  <https://jrsoftware.org/files/is6-whatsnew.htm>
* Inno Setup 7 revision history: <https://jrsoftware.org/files/is7-whatsnew.htm>
* Latest supported VC++ Redistributable (VS2026 → Win10/11 only):
  <https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170>
* MSVC ↔ toolset ↔ redist version mapping:
  <https://learn.microsoft.com/en-us/cpp/overview/compiler-versions?view=msvc-170>
* The `std::mutex` change (toolset 14.40 / VS2022 17.10, MS STL issue 4730):
  <https://github.com/microsoft/STL/issues/4730>
  <https://developercommunity.visualstudio.com/t/ABI-incompatibility-issue-between-std::m/10777003>
  · <https://learn.microsoft.com/en-us/cpp/porting/binary-compat-2015-2017?view=msvc-170>
* Doom9 — the redistributable / Windows 7 investigation thread:
  * "the last working Windows 7 redistributable is 14.44.35211" (jpsdr):
    <https://forum.doom9.net/showpost.php?s=383753a8554ef7328fbe3bd522e59a64&p=2026306&postcount=3543>
  * the mutex break, "since 14.38 the programs will not work on Windows 7"
    (pinterf; the 14.39.32551.0 baseline named there is superseded: the change
    is in 14.40, see §3.1):
    <https://forum.doom9.net/showpost.php?s=383753a8554ef7328fbe3bd522e59a64&p=2026317&postcount=3544>
  * "14.44.35211 does work on Windows 7 if KB2999226 is installed",
    "pre-14.39 VC redistributable versions will crash with Access Violation":
    <https://forum.doom9.net/showpost.php?s=383753a8554ef7328fbe3bd522e59a64&p=2026913&postcount=3584>
  * the field test on Windows Server 2008 R2 with the 19.44.35221 build:
    <https://forum.doom9.net/showpost.php?s=383753a8554ef7328fbe3bd522e59a64&p=2028005&postcount=3614>
* Project docs: `distrib/docs/english/source/avisynthdoc/contributing/`
  (`compiling_avsplus.rst`, `release_build_automation.rst`)
