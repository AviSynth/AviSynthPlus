# ---------------------------------------------------------------------------
#  CMake toolchain: macOS, cross-compiled on Windows (arm64 or x86_64)
#
#  Use clang-macos-arm64.cmake (Apple silicon) or clang-macos-x86_64.cmake
#  (Intel Macs); they set AVS_MACOS_ARCH and include this file.
#
#  Compiler: the clang of llvm-mingw (any full clang works: it has the Darwin
#  target built in). Linker: lld's Mach-O flavour, as ld64.lld (a hard link to
#  llvm-mingw's ld.lld.exe under that name, next to the DLLs it needs; lld picks
#  the flavour from its file name).
#  System headers and .tbd library stubs: Apple's MacOSX.sdk, not part of any
#  toolchain (Apple's licence): download "Command Line Tools for Xcode" with an
#  Apple ID and extract the SDK (see the cross-compiling for macOS docs).
#
#  Compiles and links only: running needs a Mac (QEMU user mode runs Linux ELF,
#  not Mach-O).
#
#  One architecture per build: the SIMD choice (NEON or Intel, with per-file
#  -mavx2 etc. flags) is made once for the whole build. A universal binary is
#  made from an arm64 and an x86_64 build with lipo -create.
# ---------------------------------------------------------------------------

set(AVS_MACOS_ARCH "arm64" CACHE STRING "Target architecture: arm64 or x86_64")
set_property(CACHE AVS_MACOS_ARCH PROPERTY STRINGS arm64 x86_64)
if(AVS_MACOS_ARCH STREQUAL "arm64")
  set(_avs_min "11.0")     # the first macOS on Apple silicon
elseif(AVS_MACOS_ARCH STREQUAL "x86_64")
  set(_avs_min "10.15")    # the oldest macOS with the C++17 library parts used (std::filesystem)
else()
  message(FATAL_ERROR "AVS_MACOS_ARCH must be arm64 or x86_64, not '${AVS_MACOS_ARCH}'")
endif()

set(CMAKE_SYSTEM_NAME Darwin)
# the target CPU: the root CMakeLists.txt picks NEON or Intel SIMD from it
set(CMAKE_SYSTEM_PROCESSOR ${AVS_MACOS_ARCH})

set(AVS_LLVM_MINGW_ROOT "C:/avsplus_build_deps/llvm-mingw-20261020-ucrt-x86_64" CACHE PATH
    "Root directory of the llvm-mingw installation (its clang is used)")
set(AVS_MACOS_SDK "C:/avsplus_build_deps/MacOSX27.2.sdk" CACHE PATH "The extracted MacOSX.sdk")
set(AVS_MACOS_LD "C:/avsplus_build_deps/macos-ld/ld64.lld.exe" CACHE FILEPATH
    "lld as ld64.lld (Mach-O linker)")
set(AVS_MACOS_MIN "${_avs_min}" CACHE STRING "Oldest macOS version to run on (deployment target)")

list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES
     AVS_LLVM_MINGW_ROOT AVS_MACOS_SDK AVS_MACOS_LD AVS_MACOS_ARCH AVS_MACOS_MIN)

get_filename_component(_avs_bin "${AVS_LLVM_MINGW_ROOT}/bin" ABSOLUTE)
foreach(_need "${_avs_bin}/clang.exe" "${_avs_bin}/clang++.exe" "${_avs_bin}/llvm-ar.exe"
              "${AVS_MACOS_SDK}/SDKSettings.json" "${AVS_MACOS_LD}")
  if(NOT EXISTS "${_need}")
    message(FATAL_ERROR "macOS cross toolchain: missing '${_need}'")
  endif()
endforeach()

set(_avs_target "${AVS_MACOS_ARCH}-apple-macos${AVS_MACOS_MIN}")
set(CMAKE_C_COMPILER   "${_avs_bin}/clang.exe")
set(CMAKE_CXX_COMPILER "${_avs_bin}/clang++.exe")
set(CMAKE_C_COMPILER_TARGET   ${_avs_target})
set(CMAKE_CXX_COMPILER_TARGET ${_avs_target})
set(CMAKE_AR     "${_avs_bin}/llvm-ar.exe"     CACHE FILEPATH "")
set(CMAKE_RANLIB "${_avs_bin}/llvm-ranlib.exe" CACHE FILEPATH "")
set(CMAKE_STRIP  "${_avs_bin}/llvm-strip.exe"  CACHE FILEPATH "")
# install_name_tool: CMake's Darwin setup requires it once an assembler language is enabled (e.g. libjpeg-turbo's
# NASM code), and cmake --install uses it. llvm-objcopy is llvm-install-name-tool when started under that name:
# a hard link install_name_tool.exe next to ld64.lld (see the cross-compiling for macOS docs).
get_filename_component(_avs_ld_dir "${AVS_MACOS_LD}" DIRECTORY)
if(EXISTS "${_avs_ld_dir}/install_name_tool.exe")
  set(CMAKE_INSTALL_NAME_TOOL "${_avs_ld_dir}/install_name_tool.exe" CACHE FILEPATH "")
endif()

set(CMAKE_OSX_SYSROOT "${AVS_MACOS_SDK}" CACHE PATH "")
set(CMAKE_OSX_DEPLOYMENT_TARGET "${AVS_MACOS_MIN}" CACHE STRING "")
set(CMAKE_OSX_ARCHITECTURES "${AVS_MACOS_ARCH}" CACHE STRING "")

# The C++ library headers of the SDK, not the ones next to clang: on Apple targets clang prefers
# <clang>/../include/c++/v1, which is llvm-mingw's libc++ (configured for mingw, without Apple's
# availability markup). Those headers call libc++.dylib functions that older macOS lacks
# (std::__hash_memory, LLVM 21): every std::hash of a pointer jumped to address 0 on macOS 15.
# The SDK headers fall back to inline code for the deployment target.
# A compile option, not CMAKE_CXX_FLAGS(_INIT): a -DCMAKE_CXX_FLAGS=... on the command line (make_release
# passes one) would drop it. Joined form, one argument: CMake de-duplicates compile options one by one.
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-stdlib++-isystem${AVS_MACOS_SDK}/usr/include/c++/v1>")

# -fuse-ld=lld: the driver passes the lld style options (-platform_version, -arch); -B: it finds
# ld64.lld in that folder (--ld-path alone would make it assume an old ld64)
get_filename_component(_avs_ld_dir "${AVS_MACOS_LD}" DIRECTORY)
set(CMAKE_EXE_LINKER_FLAGS_INIT    "-fuse-ld=lld -B${_avs_ld_dir}/")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=lld -B${_avs_ld_dir}/")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "-fuse-ld=lld -B${_avs_ld_dir}/")

# The install prefix is compiled into the core: the system plugin folder is
# <prefix>/lib/avisynth (avisynth_conf.h). CMake's default on a Windows host would be
# "C:/Program Files (x86)/AviSynth+"; /usr/local is what the macOS packages use.
set(CMAKE_INSTALL_PREFIX "/usr/local" CACHE PATH "Install prefix on the Mac (plugin folder: <prefix>/lib/avisynth)")

# install names: "@rpath/", not the "@rpath\" the generator writes on a Windows host
set(CMAKE_USER_MAKE_RULES_OVERRIDE "${CMAKE_CURRENT_LIST_DIR}/clang-macos-rules.cmake")

# libraries are searched only under these roots: the SDK, plus whatever is given on the command line
# (-DCMAKE_FIND_ROOT_PATH=<prefix of the static dependencies>, e.g. the DevIL chain)
list(APPEND CMAKE_FIND_ROOT_PATH "${AVS_MACOS_SDK}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
