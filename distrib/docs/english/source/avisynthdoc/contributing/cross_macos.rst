Cross-compiling for macOS on Windows
====================================

AviSynth+ can be built for macOS on a Windows PC, without a Mac, for Apple silicon (arm64) and for
Intel Macs (x86_64): the clang of llvm-mingw compiles for the Darwin target, lld's Mach-O flavour
links, and Apple's ``MacOSX.sdk`` gives the system headers and library stubs. The result is a
``libavisynth.dylib`` for macOS 11 and later (arm64) or macOS 10.15 and later (x86_64).

What it is good for: checking that the code compiles and links against the current Apple SDK, without
waiting for a CI run. The first build found a real error that a native build on a current Mac would
hit too (``cache.cpp`` used ``free``/``realloc`` without ``<cstdlib>``, which the libc++ of the 27.2 SDK
no longer brings in), and checked the macOS code path of the Expr NEON JIT (``MAP_JIT``) against the
real headers. The x86_64 build found why the 3.7.6 macOS release had no universal package (see
`Universal binaries`_).

What it is not: a way to run anything. The output is Mach-O; it needs macOS (QEMU user mode runs Linux
ELF programs, not macOS ones). Running the tests needs a Mac or a macOS CI runner.

Related documents:

* :doc:`posix` — building natively on Linux, macOS and BSD.
* :doc:`avsplus_external_deps_guide_manual_arm` — llvm-mingw, also used here.
* :doc:`release_build_automation` — the Windows dev builds, including Windows on ARM64.
* :doc:`compiling_avsplus` — the general build guide.

.. contents:: Table of contents
   :depth: 2


History: Macs, their CPUs and AviSynth+
---------------------------------------

+-----------+---------------------------------------------------------------------------------------+
| When      | What                                                                                  |
+===========+=======================================================================================+
| 2006      | Apple moves the Mac from PowerPC to Intel. "Universal binary" (one file with code for |
|           | both CPUs) and Rosetta (runs the other CPU's code) date from here.                    |
+-----------+---------------------------------------------------------------------------------------+
| 2019      | macOS 10.15 Catalina: 64 bit programs only; the first macOS whose C++ library has     |
|           | ``std::filesystem`` (the oldest macOS AviSynth+ can target today).                    |
+-----------+---------------------------------------------------------------------------------------+
| 2020 Mar  | AviSynth+ 3.5.0: native Linux, macOS and BSD support. Macs were Intel only, the Intel |
|           | SIMD code worked as on Windows.                                                       |
+-----------+---------------------------------------------------------------------------------------+
| 2020 May  | AviSynth+ 3.6.0: ARM support (Raspberry Pi 4); the Intel SIMD code is switched off on |
|           | other CPUs, and they get the C code.                                                  |
+-----------+---------------------------------------------------------------------------------------+
| 2020 Nov  | Apple M1, the first Apple silicon (arm64) Mac, with macOS 11 Big Sur. "Universal 2"   |
|           | binaries hold x86_64 and arm64 code; Rosetta 2 runs x86_64 programs on arm64 Macs.    |
|           | AviSynth+ runs natively on them, as C code.                                           |
+-----------+---------------------------------------------------------------------------------------+
| 2025 Apr  | AviSynth+ 3.7.5 macOS package: universal (arm64 and x86_64), macOS 13.0 and later.    |
|           | Built in one pass without any SIMD code: both halves were C only, also the Intel one. |
+-----------+---------------------------------------------------------------------------------------+
| 2025 Jun  | Apple: macOS 26 Tahoe is the last macOS for Intel Macs (versions are named after the  |
|           | year from now on: 15 Sequoia is followed by 26 Tahoe). Rosetta 2 works fully through  |
|           | macOS 27; from macOS 28 only for a few older programs (games).                        |
+-----------+---------------------------------------------------------------------------------------+
| 2025 Nov  | Homebrew 5.0: Intel Macs become Tier 3 (no tested prebuilt packages) from September   |
|           | 2026, and are dropped in September 2027.                                              |
+-----------+---------------------------------------------------------------------------------------+
| 2026      | macOS 27: Apple silicon only.                                                         |
+-----------+---------------------------------------------------------------------------------------+
| 2026 Oct  | AviSynth+ 3.7.6: NEON code for aarch64, switched on automatically. The macOS package  |
|           | is arm64 only, macOS 15.0 and later: on an Apple silicon Mac, the SIMD choice followed|
|           | the host CPU, so the x86_64 half got NEON and did not build.                          |
+-----------+---------------------------------------------------------------------------------------+
| 3.7.7     | Expr NEON JIT. CMake takes the SIMD choice from ``CMAKE_OSX_ARCHITECTURES``: a        |
|           | universal package is two builds joined with ``lipo``, and each half has its own SIMD  |
|           | code (NEON and SSE2/AVX2/AVX-512).                                                    |
+-----------+---------------------------------------------------------------------------------------+

Why a universal package is still worth making:

* Intel Macs are still in use. macOS 26 Tahoe gets security updates until about 2028, and older Intel
  Macs stay on macOS 13-15. Without an x86_64 build, their users can only build from source.
* `Homebrew <https://brew.sh>`_ (the most used package manager on macOS, run by volunteers: ``brew install
  <name>`` downloads a prebuilt package or builds it from source, with its dependencies, like
  ``apt`` on Debian/Ubuntu or MSYS2's ``pacman`` on Windows), the usual fallback, no longer tests or
  prebuilds for Intel Macs, and drops them in 2027.
* An x86_64 program running under Rosetta 2 on an Apple silicon Mac (an older Intel-only tool, an x86_64
  ffmpeg build) can only load an x86_64 library. A universal library serves both kinds of program, until
  Rosetta 2 is reduced in macOS 28.
* One installer for every Mac: nobody has to know which CPU their Mac has.
* The x86_64 half is no longer C only: it has the same SSE2/AVX2/AVX-512 code as on Windows, which
  3.7.5's universal package did not have.

When the Intel Macs drop out (after about 2028), an arm64-only package will be enough.


What is needed
--------------

+--------------------------+---------------------------------------------------------------------------+
| Item                     | Notes                                                                     |
+==========================+===========================================================================+
| llvm-mingw               | ``C:\avsplus_build_deps\llvm-mingw-<date>-ucrt-x86_64``, the same as for  |
|                          | the Windows ARM64 build. Its ``clang.exe``/``clang++.exe`` have the       |
|                          | Darwin target built in; its ``ld.lld.exe`` is also the Mach-O linker.     |
+--------------------------+---------------------------------------------------------------------------+
| Apple's ``MacOSX.sdk``   | From "Command Line Tools for Xcode" (a ``.dmg``), downloaded by you, see  |
|                          | below. Not part of any toolchain and not in this repository.              |
+--------------------------+---------------------------------------------------------------------------+
| 7-Zip                    | 21.07 or later (reads ``.dmg``/HFS+, ``.pkg``/xar). Default path          |
|                          | ``C:\Program Files\7-Zip\7z.exe``.                                        |
+--------------------------+---------------------------------------------------------------------------+
| Python 3                 | For ``avisynth-build-win\helpers\extract_macos_sdk.py``.                  |
+--------------------------+---------------------------------------------------------------------------+
| CMake and Ninja          | The Visual Studio generator cannot use another compiler.                  |
+--------------------------+---------------------------------------------------------------------------+
| Disk space               | About 1 GB for the SDK, 1 GB more in ``%TEMP%`` while extracting.         |
+--------------------------+---------------------------------------------------------------------------+


Getting the SDK
---------------

The SDK is Apple's: it may not be redistributed, so every developer downloads it with their own Apple
ID, under Apple's terms.

1. Sign in at `developer.apple.com/download/all <https://developer.apple.com/download/all/>`_ (a free
   Apple ID is enough).
2. Download **Command Line Tools for Xcode** of the newest version (e.g.
   ``Command_Line_Tools_27.2.dmg``, about 0.5 GB). The full Xcode ``.xip`` (several GB) has the same
   SDK, the smaller download is enough.


Extracting the SDK
------------------

::

    python -I avisynth-build-win\helpers\extract_macos_sdk.py D:\Download\Command_Line_Tools_27.2.dmg C:\avsplus_build_deps

It creates ``C:\avsplus_build_deps\MacOSX<version>.sdk`` (``MacOSX27.2.sdk`` from the 27.2 tools)::

    dmg -> Command Line Tools.pkg
    CLTools_macOSNMOS_SDK.pkg -> Payload
    pbzx -> cpio
    cpio -> C:\avsplus_build_deps\MacOSX27.2.sdk
    files 27943, symlinks resolved 8191, unresolved 1, skipped (names Windows cannot store) 5569
    done: C:\avsplus_build_deps\MacOSX27.2.sdk

How, and why a script is needed:

* 7-Zip takes ``Command Line Tools.pkg`` out of the ``.dmg``, and the ``Payload`` of the SDK
  sub-package out of the ``.pkg``. The package has two SDKs: ``CLTools_macOSNMOS_SDK.pkg``, the newest
  macOS (default), and ``CLTools_macOSLMOS_SDK.pkg``, the previous one (``--sdk LMOS``).
* The payload is *pbzx*, Apple's chunked xz compression, which 7-Zip cannot read. The script decodes it
  into a plain cpio archive.
* The script extracts the cpio archive itself: 7-Zip would write the symlinks as small text files
  holding the target path, and then e.g. ``Foundation.framework/Headers`` (a symlink to
  ``Versions/Current/Headers``) would not be a folder. Each symlink becomes hard links to the files of
  its target: on NTFS they take no space (about 0.9 GB instead of 2.5 GB with copies).
* Names that Windows cannot store are skipped: all of them are man pages (e.g. ``APR::Base64.3pm``),
  not needed for building. One symlink of a private framework has no target in the SDK
  (``Ensemble.framework``); nothing uses it.

Options: ``--sdk NMOS|LMOS``, ``--7z <path of 7z.exe>``. The output folder must not exist yet.


The Mach-O linker
-----------------

lld picks its flavour from the name it is started with: as ``ld64.lld`` it is the Mach-O linker. The
clang driver looks for ``ld64.lld`` in the folder given with ``-B``. Make a folder with that name and
the three DLLs ``ld.lld.exe`` needs, as hard links to the files of llvm-mingw (no copies, the llvm-mingw
folder is not changed). In PowerShell::

    $B = 'C:\avsplus_build_deps\llvm-mingw-20261020-ucrt-x86_64\bin'
    $D = 'C:\avsplus_build_deps\macos-ld'
    New-Item -ItemType Directory $D
    New-Item -ItemType HardLink -Path "$D\ld64.lld.exe" -Target "$B\ld.lld.exe"
    New-Item -ItemType HardLink -Path "$D\install_name_tool.exe" -Target "$B\llvm-objcopy.exe"
    foreach ($f in 'libLLVM-23.dll', 'libc++.dll', 'libunwind.dll') {
      New-Item -ItemType HardLink -Path "$D\$f" -Target "$B\$f"
    }
    & "$D\ld64.lld.exe" --version

The DLL names follow the llvm-mingw version (``libLLVM-23.dll`` for LLVM 23); ``llvm-objdump -p
ld.lld.exe`` lists them. Hard links need the same drive; with another drive copy the files.

``install_name_tool.exe`` is the same trick: ``llvm-objcopy`` works as ``llvm-install-name-tool``
when started under that name. CMake's Darwin setup requires it as soon as a project enables an
assembler language (libjpeg-turbo's NASM code, in the DevIL chain), and ``cmake --install`` uses it.
The toolchain picks it up from the folder of ``ld64.lld``.


Configure and build
-------------------

::

    cmake -S . -B avisynth-build-win\bld_macos_arm64 -G Ninja ^
      -DCMAKE_TOOLCHAIN_FILE=avisynth-build-win\toolchains\clang-macos-arm64.cmake ^
      -DAVS_MACOS_SDK=C:/avsplus_build_deps/MacOSX27.2.sdk ^
      -DCMAKE_BUILD_TYPE=Release -DENABLE_PLUGINS=OFF
    cmake --build avisynth-build-win\bld_macos_arm64 --parallel 8

Output: ``avisynth-build-win\bld_macos_arm64\avs_core\libavisynth.3.7.6.dylib`` (with the
``libavisynth.dylib`` and ``libavisynth.<so-version>.dylib`` links).

For Intel Macs, the same with ``clang-macos-x86_64.cmake`` and another build folder
(``bld_macos_x64``); it builds the SSE2/AVX2/AVX-512 code instead of NEON
(``Target platform not specified; defaulting to Host (x86_64), INTEL_SIMD set ON``).

The toolchain files, in ``avisynth-build-win\toolchains``: ``clang-macos-arm64.cmake`` and
``clang-macos-x86_64.cmake`` set ``AVS_MACOS_ARCH`` and include ``clang-macos.cmake``:

* ``CMAKE_SYSTEM_NAME Darwin``; ``CMAKE_SYSTEM_PROCESSOR`` and ``CMAKE_OSX_ARCHITECTURES`` = the target
  CPU; target ``arm64-apple-macos11.0`` or ``x86_64-apple-macos10.15``; ``CMAKE_OSX_SYSROOT`` = the SDK.
* Deployment target (``AVS_MACOS_MIN``): 11.0 for arm64 (the first macOS on Apple silicon), 10.15 for
  x86_64 (the oldest one with ``std::filesystem`` in its C++ library). It can be raised, e.g.
  ``-DAVS_MACOS_MIN=13.0``.
* Linker flags ``-fuse-ld=lld -B<folder of ld64.lld>``: with ``-fuse-ld=lld`` the driver passes the
  options lld needs (``-platform_version``, ``-arch``). ``--ld-path`` alone does not work: the driver
  then assumes an old Apple ``ld64`` and lld stops with "must specify -platform_version".
* ``-stdlib++-isystem <SDK>/usr/include/c++/v1``: the C++ library headers of the SDK. For an Apple
  target clang prefers the libc++ headers next to itself (``<llvm-mingw>/include/c++/v1``), which are
  configured for mingw and have no Apple availability markup. With those, the build calls
  ``libc++.dylib`` functions that only newer macOS versions have (e.g. ``std::__hash_memory``,
  libc++ 21), and such a call jumps to address 0. See
  `The typical error: the C++ library headers of the wrong platform`_.
* ``llvm-ar``, ``llvm-ranlib``, ``llvm-strip`` of llvm-mingw.
* Cache variables: ``AVS_LLVM_MINGW_ROOT``, ``AVS_MACOS_SDK``, ``AVS_MACOS_LD`` (the ``ld64.lld.exe``),
  ``AVS_MACOS_ARCH``, ``AVS_MACOS_MIN``.
* ``CMAKE_INSTALL_PREFIX`` ``/usr/local``: the prefix is compiled into the core, its system plugin
  folder is ``<prefix>/lib/avisynth``. CMake's default on a Windows host would be
  ``C:/Program Files (x86)/AviSynth+``.
* Libraries are searched only in the SDK and in the folders given with ``-DCMAKE_FIND_ROOT_PATH``
  (the prefixes of the static dependencies).
* ``clang-macos-rules.cmake`` (``CMAKE_USER_MAKE_RULES_OVERRIDE``): on a Windows host the Ninja generator
  writes the install name folder as a Windows path, so the library's own name (``LC_ID_DYLIB``) would
  be ``@rpath\libavisynth.14.dylib``. A program linked against it would look for that name on the Mac
  and not find it. The rule writes ``@rpath/`` literally.

NEON is switched on by the build as for any aarch64 target (``Target is aarch64, turn NEON_SIMD ON``).


Plugins and their dependencies
------------------------------

The bundled plugins that make sense on macOS: ConvertStacked and Shibatch (no dependencies),
TimeStretch (SoundTouch) and ImageSeq (DevIL). DirectShowSource and VDubFilter are Windows only. Both
dependencies are built from source here, statically, for each architecture:

* SoundTouch: ``avisynth-build-win\helpers\makesoundtouch.bat`` builds the macOS arm64 and x86_64
  libraries too, when the SDK exists: ``C:\avsplus_build_deps\macos-arm64``, ``macos-x86_64``.
* DevIL and its image libraries (zlib-ng, xz, libjpeg-turbo, libpng, jbigkit, libdeflate, lerc, zstd,
  libtiff, libsquish, JasPer): ``avisynth-build-win\helpers\makedevil.ps1 -Target macos-arm64`` and
  ``-Target macos-x86_64``, from the same pinned sources as the Windows builds:
  ``C:\avsplus_build_deps\devil-macos-arm64``, ``devil-macos-x86_64``. ImageSeq then contains DevIL,
  as in the official macOS package: no library outside macOS is needed. Two macOS specific settings:
  libsquish without its SSE2 code on arm64 (its CMake file adds ``-msse2`` for every non-Windows
  target), and libjpeg-turbo's x86 SIMD code needs NASM (without it on ``PATH`` it is built without
  SIMD).

A plugin build passes the static libraries as for the Windows ARM64 build, e.g. for ImageSeq
``-DIL_LIBRARIES=<the whole chain>``, ``-DILU_LIBRARIES``, ``-DIL_INCLUDE_DIR``,
``-DCMAKE_CXX_FLAGS=-DIL_STATIC_LIB``; ``build_release.bat`` below does all of it.


The macOS package in build_release.bat
--------------------------------------

``avisynth-build-win\build_release.bat`` builds macOS next to the Windows variants (switch
``BUILD_MACOS``, on by default; skipped with a warning when the SDK, ``ld64.lld`` or Python is
missing). Only the macOS step::

    set BUILD_XP=0& set BUILD_CLANG=0& set BUILD_V145=0& set BUILD_WIN7=0& set BUILD_ARM64=0
    call avisynth-build-win\build_release.bat

It builds arm64 and x86_64 (``bld_macos_arm64``, ``bld_macos_x86_64``), with TimeStretch and ImageSeq
when their dependencies exist for both, then ``helpers\make_macos_package.py`` writes
``AviSynthPlus_<build>_macOS_10.15+_universal-filesonly.tar.xz`` into the build's folder, and
``helpers\make_macos_pkg.py`` the installer ``AviSynthPlus_<build>_macOS_10.15+_universal.pkg`` (see
`The installer (.pkg)`_). The ``.tar.xz`` has the layout of the official macOS packages::

    usr/local/lib/libavisynth.3.7.6.dylib          universal (x86_64 + arm64)
    usr/local/lib/libavisynth.14.dylib -> libavisynth.3.7.6.dylib
    usr/local/lib/libavisynth.dylib    -> libavisynth.14.dylib
    usr/local/lib/avisynth/lib*.dylib              the plugins, universal
    usr/local/lib/pkgconfig/avisynth.pc
    usr/local/include/avisynth/...                 avs/arch.h chooses arm64 or x86_64 by the compiler
    usr/local/share/doc/avisynth/examples/c_loader/...
    gpl.txt, lgpl_for_used_libs.txt, OFL.TXT

* Universal files without ``lipo``: ``helpers\macho_lipo.py`` writes the fat header and puts the two
  files after it unchanged (x86_64 at 4 KB, arm64 at 16 KB alignment, as Apple's ``lipo``); their ad
  hoc signatures stay valid. ``python -I macho_lipo.py -info <file>`` lists the slices.
* A ``.tar.xz``, not a folder: the library links are symlinks, which a Windows folder cannot hold
  reliably. Python's ``tarfile`` writes them.
* "10.15+": the x86_64 half runs on macOS 10.15 and later; the arm64 half on 11.0 and later, which is
  every Apple silicon Mac.
* Not made here: signing with a Developer ID and notarization (they need the paid Apple Developer
  Program; the official packages are not signed either: ad hoc signed code, unsigned ``.pkg``).


The installer (.pkg)
--------------------

From the same files, ``helpers\make_macos_pkg.py`` writes
``AviSynthPlus_<build>_macOS_10.15+_universal.pkg``, without Apple's ``pkgbuild``/``productbuild``,
in the structure of the official 3.7.5/3.7.6 installers (which were made with ``productbuild``)::

    <name>.pkg (xar archive)
      Distribution             installer script: title, pages, the macOS version check (10.15),
                               hostArchitectures="arm64,x86_64"
      Resources/               welcome.html, conclusion.html, LICENSE.txt (gpl.txt), banner.png
      AviSynth+.pkg/           the component package, identifier org.AviSynth+.<version>
        PackageInfo
        Bom                    Bill of Materials: every path with mode, owner, size, checksum
        Payload                gzip'd cpio (odc): ./Library/AviSynth+/<version>/{include,lib,share}
        Scripts                gzip'd cpio: postinstall, copies them to /usr/local

As in the official installers, the files are installed to ``/Library/AviSynth+/<version>`` and the
``postinstall`` script copies them to ``/usr/local`` (the core looks for plugins in
``/usr/local/lib/avisynth``). Differences: no ``chmod -R 755`` in ``postinstall`` (the payload carries
the modes: the headers are not executable), and ``mkdir -p /usr/local`` first. The banner is
``distrib/Icons/Rastered/AvsPlusIcon128.png``, drawn bottom-left, which looks like the official banner.

The formats, as written by the script:

* xar: 28 byte header, zlib'd XML table of contents, then the heap; SHA-1 checksums, the TOC's first.
  ``Distribution``, ``PackageInfo``, ``Bom`` and the pages zlib'd in the heap, ``Payload`` and
  ``Scripts`` stored (they are gzip'd already). 7-Zip opens it and checks the checksums
  (``7z t <name>.pkg``).
* Bom ("BOMStore"): the block table, and the variables ``BomInfo``, ``Paths``, ``HLIndex``, ``VIndex``,
  ``Size64``. A path record holds type, mode, owner, mtime, size and the POSIX ``cksum`` CRC; a symlink
  also its target; a Mach-O file its slices (CPU type, subtype, size, checksum each). Checked against
  the official installers: for their payloads, ``python -I make_macos_pkg.py --check-bom <Payload>
  <Bom>`` gives the same record for every file, symlink and Mach-O file (the 3.7.5 universal and the
  3.7.6 arm64 one). What differs comes from the Mac it was made on: folder sizes (APFS counts the
  ``.DS_Store`` files there), the path count in ``BomInfo``. ``HLIndex`` is written empty, as
  bomutils' ``mkbom`` does.

Not tested on a Mac yet. On a macOS GitHub Actions runner: ``sudo installer -pkg <name>.pkg -target /``
(the command line installer does not ask Gatekeeper), then load ``/usr/local/lib/libavisynth.dylib``.
For users the unsigned ``.pkg`` behaves as the official one: macOS asks for confirmation (macOS 15 and
later: System Settings, Privacy & Security, "Open Anyway").


Universal binaries
------------------

A universal (fat) binary holds an arm64 and an x86_64 build in one file. It cannot be compiled in one
pass (``-DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"``): the build compiles either the NEON or the Intel
SIMD code, with per-file flags such as ``-mavx2``, and both halves would get the same. CMake stops
with a message for such a list. Build each architecture in its own folder, then join them on a Mac::

    lipo -create bld_macos_arm64/avs_core/libavisynth.3.7.6.dylib \
      bld_macos_x64/avs_core/libavisynth.3.7.6.dylib -output libavisynth.3.7.6.dylib

(llvm-mingw has no ``llvm-lipo``.) The 3.7.5 universal package was a one-pass build without any SIMD
code: both halves were C only. Since 3.7.6, NEON is switched on automatically. The SIMD choice
followed the host CPU, so an x86_64 build on an Apple silicon Mac got NEON and failed. Now it follows
``CMAKE_OSX_ARCHITECTURES``.


Checking the result
-------------------

::

    file avs_core/libavisynth.3.7.6.dylib
    # Mach-O 64-bit arm64 dynamically linked shared library
    llvm-nm -u avs_core/libavisynth.3.7.6.dylib

The undefined symbols are what the library takes from macOS; e.g. ``_pthread_jit_write_protect_np``,
``_sys_icache_invalidate`` and ``_mmap`` show that the Expr JIT's macOS path is built in.

A program against the library, e.g. the Expr test tool of ``helper/expr_jit_check``::

    clang++ --target=arm64-apple-macos11.0 -isysroot C:/avsplus_build_deps/MacOSX27.2.sdk -std=c++17 -O2 ^
      -I avs_core/include -I avisynth-build-win/bld_macos_arm64/avs_core expr_cmp.cpp ^
      avisynth-build-win/bld_macos_arm64/avs_core/libavisynth.dylib ^
      -fuse-ld=lld -B C:/avsplus_build_deps/macos-ld/ -o expr_cmp


The typical error: the C++ library headers of the wrong platform
----------------------------------------------------------------

This is the trap of this cross build, and it does not show up until the program runs on a Mac.

**What happens.** For an Apple target, clang takes the libc++ headers next to its own binary
(``<llvm-mingw>/include/c++/v1``) before the SDK's (``<SDK>/usr/include/c++/v1``). llvm-mingw
ships its own libc++ for Windows, so its headers are found first. They are newer (libc++ 23 in
llvm-mingw 20261020; libc++ 22 in the 27.2 SDK) and configured for mingw.

**Why it breaks.** On macOS, libc++ is part of the operating system: a program runs with the
``libc++.1.dylib`` of the macOS it runs on, not a copy shipped with it. Apple's SDK headers know
which macOS version first had each libc++ function (availability markup). For an older deployment
target they use inline code instead of a newer library function. llvm-mingw's headers lack that
markup and take the newest library for granted. The Windows counterpart is a program built with a
new MSVC toolset running with an older VC++ redistributable. There, though, the loader refuses to
start it ("entry point not found").

**How it shows.** The library loads, the plugins autoload, and the first call to the missing function
crashes with ``Segmentation fault: 11``, ``EXC_BAD_ACCESS (code=1, address=0x0)`` at frame
``0x0000000000000000``, called from inlined libc++ code (``std::hash``, ``unordered_map``,
``std::string``). In r5089 it was ``std::__hash_memory`` (in the dylib since libc++ 21, not in
macOS 15): every ``std::hash`` of a pointer called it, and the first ``unordered_map<IClip*, ...>``
insert in ``ScriptEnvironment::Invoke`` crashed at the first ``BlankClip``. Both slices had it, and
the build itself gave no warning.

**The fix.** The toolchain file passes ``-stdlib++-isystem <SDK>/usr/include/c++/v1``, which replaces
clang's default C++ header folder. Every library that goes into the package is built with it,
including the static dependencies (DevIL chain, SoundTouch). After a toolchain change, rebuild them
too (``makedevil.ps1 -Clean``, ``makesoundtouch.bat``).

**How to check without a Mac.**

* The libc++ version is in the ABI tag of the inline functions. Their mangled names end in
  ``B<length><letters><version>``, e.g. ``B9nqe230104`` for libc++ 23.1.4. All tags in a dylib must
  match ``_LIBCPP_VERSION`` in ``<SDK>/usr/include/c++/v1/__config`` (220106 for the 27.2 SDK).
* ``llvm-objdump --macho --bind --lazy-bind <dylib>`` lists the imports. ``__hash_memory`` among
  the ``libc++`` ones is the known sign.
* The check stage of ``make_release`` does both and stops the release.


Limits and notes
----------------

* The cross build itself runs nothing: the output needs macOS. On a Mac the same code builds natively, see
  :doc:`posix`. The packages were tested on GitHub's macOS runners, from a throwaway branch of a fork
  that held only a workflow, the packages and a C API test program: install with Apple's
  ``installer``, then check the core, plugin autoload, Expr JIT == C, ImageSeq and TimeStretch.
* lld signs the output ad hoc (``LC_CODE_SIGNATURE``), as macOS on Apple silicon requires. A release
  package still needs Apple's signing and notarization.
* Tried: the core and the plugins (ConvertStacked, Shibatch, TimeStretch, ImageSeq), arm64 and
  x86_64, and the universal package (27.2 SDK, llvm-mingw 20261020 with LLVM 23.1.4). Run on
  macOS 15.7: Apple silicon (natively, and the x86_64 slice under Rosetta 2) and Intel (i7-8700B),
  all checks passed, including the Expr NEON JIT on Apple silicon.
* The warnings of such a build (``sprintf`` deprecated in the macOS SDK, ``M_PI`` redefined) are known;
  a new warning or error is worth a look.


Troubleshooting
---------------

``ld64.lld: error: must specify -platform_version`` / ``missing or unsupported -arch arm64``
  The driver did not know that the linker is lld: use ``-fuse-ld=lld -B<folder>``, not ``--ld-path``.

Segmentation fault on the Mac, ``EXC_BAD_ACCESS`` at address 0 in a libc++ function (``std::hash``, ``unordered_map``)
  Built with llvm-mingw's libc++ headers instead of the SDK's: the call goes to a ``libc++.dylib``
  function that this macOS version does not have. The toolchain file passes
  ``-stdlib++-isystem <SDK>/usr/include/c++/v1``. Rebuild the static dependencies too.

``ld64.lld.exe`` does nothing, exit code 127
  A DLL is missing next to it (``libLLVM-23.dll``, ``libc++.dll``, ``libunwind.dll``).

``extract_macos_sdk.py``: ``[WinError 112]``
  The disk is full. The SDK takes about 0.9 GB, the temporary cpio archive about 1 GB in ``%TEMP%``.

``error: use of undeclared identifier 'free'`` (or another standard function)
  A missing standard include that an older libc++ brought in indirectly: add the header (``<cstdlib>``,
  ``<cstring>``, ``<algorithm>``...) to the source file. The same error would appear on a current Mac.
